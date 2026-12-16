//! `yowie` entry point for **`Yowie-2B`** (Apache-2.0, `PRGRN\0\0\x02` single-file artifact).

pub mod cli;
pub mod server;

pub const DEFAULT_MODEL_PATH: &str = "models/yowie-2b/yowie-2b.bin";

use std::path::PathBuf;
use std::process::ExitCode;

use cli::{run_chat, run_embed, run_system_one, usage};
use server::run_serve;

/// Fixed internal bench workload: streamed pieces counted before the receiver is
/// dropped to stop generation. Measurement constant only — deliberately NOT a
/// user-facing flag: generation itself is uncappable (EOS / stop / context-full).
const BENCH_TARGET_PIECES: usize = 96;
/// Warmup piece count per prompt (same stop-by-drop mechanism, smaller count).
const BENCH_WARMUP_PIECES: usize = 8;

enum BenchPrompt {
    Ids(Vec<u32>),
    Text(String),
}

/// Generate until `target` streamed pieces arrive (or EOS), then drop the piece
/// receiver: the async worker maps a closed receiver to its `should_stop`
/// predicate, so generation ends there and returns its report. The sync
/// `YowieEngine` streaming API carries no stop predicate, which is why the
/// bench runs on `AsyncEngineHandle`. Returns the report (whose token/s and
/// generated-token counts cover the pieces actually generated) plus the
/// number of pieces actually received before stopping.
async fn bench_generate(
    handle: &yowie_engine::model::AsyncEngineHandle,
    prompt: BenchPrompt,
    target: usize,
) -> yowie_engine::Result<(yowie_engine::model::GenerationReport, usize)> {
    use yowie_engine::sampler::SamplingParams;

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let worker = handle.clone();
    let gen_task = tokio::spawn(async move {
        match prompt {
            BenchPrompt::Ids(ids) => {
                worker
                    .generate_ids(ids, SamplingParams::default(), Some(tx))
                    .await
            }
            BenchPrompt::Text(text) => {
                worker
                    .generate_text(text, SamplingParams::default(), Some(tx))
                    .await
            }
        }
    });
    let mut pieces = 0_usize;
    while pieces < target {
        match rx.recv().await {
            Some(_) => pieces += 1,
            None => break,
        }
    }
    drop(rx);
    let report = gen_task.await.map_err(|e| {
        yowie_engine::Error::InvalidArgument(format!("bench worker join failed: {e}"))
    })??;
    Ok((report, pieces))
}

async fn run_bench(args: &[String]) -> yowie_engine::Result<()> {
    use yowie_engine::artifact::write_synthetic_lm_artifact;
    use yowie_engine::model::{AsyncEngineHandle, YowieEngine};

    let mut model_path = PathBuf::from(DEFAULT_MODEL_PATH);
    let mut model_explicit = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                model_explicit = true;
                model_path = PathBuf::from(cli::flag_value(args, &mut i, "--model")?);
            }
            other => {
                return Err(yowie_engine::Error::InvalidArgument(format!(
                    "unknown bench option {other:?}"
                )));
            }
        }
    }
    if model_explicit && !model_path.exists() {
        return Err(yowie_engine::Error::InvalidArgument(format!(
            "model path does not exist: {}",
            model_path.display()
        )));
    }

    let tmp_dir = if model_path.exists() {
        None
    } else {
        let dir = std::env::temp_dir().join(format!("yowie_bench_{}", std::process::id()));
        tokio::fs::create_dir_all(&dir).await?;
        let synth_path = dir.join("yowie-synth.bin");
        let sp = synth_path.clone();
        tokio::task::spawn_blocking(move || write_synthetic_lm_artifact(&sp, false))
            .await
            .map_err(|e| {
                yowie_engine::Error::InvalidArgument(format!("bench init failed: {e}"))
            })??;
        model_path = synth_path;
        Some(dir)
    };

    let file_mb = std::fs::metadata(&model_path)?.len() as f64 / (1024.0 * 1024.0);
    let handle = AsyncEngineHandle::open(&model_path).await?;
    let status = handle.status().await?;
    let is_synth = tmp_dir.is_some();
    let (plain, plain_pieces, rust_code, rust_pieces) = if is_synth {
        let ids: Vec<u32> = (10..74).collect();
        let _ = bench_generate(
            &handle,
            BenchPrompt::Ids(ids[..16].to_vec()),
            BENCH_WARMUP_PIECES,
        )
        .await?;
        let (r1, p1) =
            bench_generate(&handle, BenchPrompt::Ids(ids.clone()), BENCH_TARGET_PIECES).await?;
        let (r2, p2) = bench_generate(&handle, BenchPrompt::Ids(ids), BENCH_TARGET_PIECES).await?;
        (r1, p1, r2, p2)
    } else {
        let _ = bench_generate(
            &handle,
            BenchPrompt::Text(YowieEngine::format_chat_prompt("Hi")),
            BENCH_WARMUP_PIECES,
        )
        .await?;
        let (r1, p1) = bench_generate(
            &handle,
            BenchPrompt::Text(YowieEngine::format_chat_prompt(
                "Explain how a binary search tree works in three concise bullet points.",
            )),
            BENCH_TARGET_PIECES,
        )
        .await?;
        let (r2, p2) = bench_generate(
            &handle,
            BenchPrompt::Text(YowieEngine::format_chat_prompt(
                "Write a Rust function `fn binary_search<T: Ord>(s: &[T], target: &T) -> Option<usize>`.",
            )),
            BENCH_TARGET_PIECES,
        )
        .await?;
        (r1, p1, r2, p2)
    };
    drop(handle);

    if let Some(dir) = tmp_dir {
        let _ = tokio::fs::remove_dir_all(&dir).await;
    }
    let mut report = serde_json::json!({
            "model": "yowie-2b",
            "device": status.device,
            "ane": status.ane_enabled,
            "loop_depth": status.loop_depth,
            "has_mtp": status.has_mtp,
            "has_lt2": status.has_lt2,
            "has_vision": status.has_vision,
            "vision_loaded": status.vision_loaded,
            "has_aux": status.has_aux,
            "artifact_mib": (file_mb * 100.0).round() / 100.0,
            "bench_target_pieces": BENCH_TARGET_PIECES,
            "plain_prefill_ms": (plain.prefill_ms * 10.0).round() / 10.0,
            "plain_prefill_tok_per_s": (plain.prefill_tok_per_s * 10.0).round() / 10.0,
            "plain_decode_tok_per_s": (plain.decode_tok_per_s * 10.0).round() / 10.0,
            "plain_generated_tokens": plain.generated_tokens,
            "plain_pieces": plain_pieces,
            "plain_drafted": plain.drafted_tokens,
            "plain_accepted": plain.accepted_tokens,
            "rust_decode_tok_per_s": (rust_code.decode_tok_per_s * 10.0).round() / 10.0,
            "rust_generated_tokens": rust_code.generated_tokens,
            "rust_pieces": rust_pieces,
            "rust_drafted": rust_code.drafted_tokens,
            "rust_accepted": rust_code.accepted_tokens,
            "plain_decode_encode_ms": (plain.decode_encode_ms * 10.0).round() / 10.0,
            "plain_decode_cpu_ms": (plain.decode_cpu_ms * 10.0).round() / 10.0,
            "plain_decode_dispatches": plain.decode_dispatches,
            "rust_decode_encode_ms": (rust_code.decode_encode_ms * 10.0).round() / 10.0,
            "rust_decode_cpu_ms": (rust_code.decode_cpu_ms * 10.0).round() / 10.0,
            "rust_decode_dispatches": rust_code.decode_dispatches,
    });
    if is_synth {
        report["synthetic"] = serde_json::json!(true);
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

async fn run_convert(args: &[String]) -> yowie_engine::Result<()> {
    use yowie_engine::convert::{ConvertOptions, convert_yowie_2b};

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
                return Err(yowie_engine::Error::InvalidArgument(format!(
                    "unknown convert option {other:?}"
                )));
            }
        }
    }

    let src = src_dir.ok_or_else(|| {
        yowie_engine::Error::InvalidArgument(
            "usage: yowie convert --src <hf-dir> [--out PATH] [--prequant FILE] [--lt2 FILE] [--aux FILE] [--s1-lora DIR]"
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
        .map_err(|e| yowie_engine::Error::InvalidArgument(format!("convert join: {e}")))??;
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
