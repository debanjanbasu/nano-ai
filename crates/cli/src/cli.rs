//! Interactive CLI commands (`chat`, `systemone`, `embed`) and streaming terminal renderer for
//! **`Yowie-2B`**.

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::PathBuf;

use console::{Style, Term};
use yowie_engine::model::{YowieEngine, WIDTH};
use yowie_engine::sampler::SamplingParams;
use syntect::easy::HighlightLines;
use syntect::highlighting::ThemeSet;
use syntect::parsing::SyntaxSet;
use syntect::util::as_24_bit_terminal_escaped;
use termimad::MadSkin;

use super::DEFAULT_MODEL_PATH;

/// Print the CLI usage banner.
pub fn usage() {
    eprintln!("Usage: yowie <command> [options]");
    eprintln!();
    eprintln!("Commands:");
    eprintln!("  chat [--model PATH] [--image PATH] [--json] <prompt>");
    eprintln!("  systemone [--model PATH] [--image PATH] <request-json-or-@file>");
    eprintln!("  embed [--model PATH] [--image PATH] <text>");
    eprintln!("  serve [--model PATH] [--host 127.0.0.1] [--port 8080] (loopback only)");
    eprintln!(
        "  convert --src <hf-dir> [--out PATH] [--prequant FILE] [--lt2 FILE] [--aux FILE] [--s1-lora DIR]"
    );
    eprintln!("  bench [--model PATH]");
}

/// Fetch the value following a flag, advancing `idx` past both; error if the value is missing.
pub(crate) fn flag_value<'a>(
    args: &'a [String],
    idx: &mut usize,
    flag: &str,
) -> yowie_engine::Result<&'a str> {
    args.get(*idx + 1).map_or_else(
        || {
            Err(yowie_engine::Error::InvalidArgument(format!(
                "{flag} requires a value"
            )))
        },
        |v| {
            *idx += 2;
            Ok(v.as_str())
        },
    )
}

/// Fetch and parse the numeric value following a flag.
pub(crate) fn flag_value_parse<T: std::str::FromStr>(
    args: &[String],
    idx: &mut usize,
    flag: &str,
) -> yowie_engine::Result<T> {
    let v = flag_value(args, idx, flag)?;
    v.parse()
        .map_err(|_| yowie_engine::Error::InvalidArgument(format!("invalid {flag} value {v:?}")))
}

fn configure_skin() -> MadSkin {
    use termimad::crossterm::style::{Attribute, Color};
    let mut skin = MadSkin::default();
    skin.bold.set_fg(Color::Cyan);
    skin.italic.set_fg(Color::Magenta);
    skin.inline_code.set_fg(Color::Yellow);
    skin.code_block.set_fg(Color::Green);
    skin.code_block.left_margin = 2;
    if let Some(h0) = skin.headers.first_mut() {
        h0.set_fg(Color::Cyan);
        h0.add_attr(Attribute::Bold);
    }
    if let Some(h1) = skin.headers.get_mut(1) {
        h1.set_fg(Color::Blue);
        h1.add_attr(Attribute::Bold);
    }
    skin
}

fn replace_boxed(input: &str, is_tty: bool) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(pos) = rest.find("\\boxed{") {
        out.push_str(rest.get(..pos).unwrap_or_default());
        let after = rest.get(pos + 7..).unwrap_or_default();
        let mut depth = 1_usize;
        let mut end = None;
        for (i, ch) in after.char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        if let Some(end_idx) = end {
            let inner = after.get(..end_idx).unwrap_or_default();
            let rendered = unicodeit::replace(inner);
            if is_tty {
                let badge = Style::new().bold().bright().green().for_stdout();
                let _ = write!(out, "【 {} 】", badge.apply_to(rendered));
            } else {
                let _ = write!(out, "[ {rendered} ]");
            }
            rest = after.get(end_idx + 1..).unwrap_or_default();
        } else {
            out.push_str("\\boxed{");
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

fn replace_latex_macros(input: &str) -> String {
    let mut s = input
        .replace("\\left", "")
        .replace("\\right", "")
        .replace("\\,", " ")
        .replace("\\;", " ")
        .replace("\\quad", "  ")
        .replace("\\!", "");
    while let Some(pos) = s.find("\\frac{") {
        let tail = s.get(pos + 6..).unwrap_or_default();
        let Some(end1) = tail.find('}') else { break };
        let after1 = tail.get(end1 + 1..).unwrap_or_default();
        let Some(after2) = after1.strip_prefix('{') else {
            break;
        };
        let Some(end2) = after2.find('}') else { break };
        let num = tail.get(..end1).unwrap_or_default();
        let den = after2.get(..end2).unwrap_or_default();
        let replacement = format!("({num})/({den})");
        let total_len = 6 + end1 + 1 + 1 + end2 + 1;
        s.replace_range(pos..pos + total_len, &replacement);
    }
    s
}

/// Convert inline LaTeX macros and `\boxed{...}` badges into clean Unicode terminal output.
#[must_use]
pub fn preprocess_math_and_markdown(line: &str, is_tty: bool) -> String {
    let step1 = replace_latex_macros(line);
    let step2 = replace_boxed(&step1, is_tty);
    if step2.contains('\\') {
        unicodeit::replace(&step2)
    } else {
        step2
    }
}

struct TerminalStreamer {
    term: Term,
    skin: MadSkin,
    pending_line: String,
    in_code_fence: bool,
    code_lang: String,
    syntax_set: SyntaxSet,
    theme_set: ThemeSet,
    write_error: Option<std::io::Error>,
}

impl TerminalStreamer {
    fn new() -> Self {
        Self {
            term: Term::stdout(),
            skin: configure_skin(),
            pending_line: String::new(),
            in_code_fence: false,
            code_lang: String::new(),
            syntax_set: SyntaxSet::load_defaults_newlines(),
            theme_set: ThemeSet::load_defaults(),
            write_error: None,
        }
    }

    fn note(&mut self, result: std::io::Result<()>) {
        if let Err(e) = result
            && self.write_error.is_none()
        {
            self.write_error = Some(e);
        }
    }

    const fn take_error(&mut self) -> Option<std::io::Error> {
        self.write_error.take()
    }

    fn flush_line(&mut self, line: &str) {
        if self.write_error.is_some() {
            return;
        }
        let is_tty = self.term.is_term();
        let trimmed = line.trim_start();
        if let Some(lang) = trimmed.strip_prefix("```") {
            if self.in_code_fence {
                self.in_code_fence = false;
                self.code_lang.clear();
                if is_tty {
                    let border = Style::new().dim().for_stdout();
                    self.note(
                        self.term
                            .write_line(&format!("{}", border.apply_to("  ╰───"))),
                    );
                } else {
                    self.note(self.term.write_line("```"));
                }
            } else {
                self.in_code_fence = true;
                lang.trim().clone_into(&mut self.code_lang);
                if is_tty {
                    let label = if self.code_lang.is_empty() {
                        "code"
                    } else {
                        self.code_lang.as_str()
                    };
                    let border = Style::new().dim().for_stdout();
                    self.note(
                        self.term
                            .write_line(&format!("{}", border.apply_to(format!("  ╭─ {label} ")))),
                    );
                } else {
                    self.note(self.term.write_line(line));
                }
            }
            return;
        }
        if self.in_code_fence {
            if is_tty {
                let syntax = self
                    .syntax_set
                    .find_syntax_by_token(&self.code_lang)
                    .unwrap_or_else(|| self.syntax_set.find_syntax_plain_text());
                let theme = self
                    .theme_set
                    .themes
                    .get("base16-ocean.dark")
                    .or_else(|| self.theme_set.themes.values().next());
                if let Some(theme) = theme {
                    let mut h = HighlightLines::new(syntax, theme);
                    let with_nl = format!("{line}\n");
                    if let Ok(ranges) = h.highlight_line(&with_nl, &self.syntax_set) {
                        let escaped = as_24_bit_terminal_escaped(&ranges, false);
                        self.note(self.term.write_str(&format!("  │ {escaped}\x1b[0m")));
                        return;
                    }
                }
            }
            self.note(self.term.write_line(line));
            return;
        }
        let processed = preprocess_math_and_markdown(line, is_tty);
        if is_tty {
            let rendered = self.skin.inline(&processed);
            self.note(self.term.write_line(&format!("{rendered}")));
        } else {
            self.note(self.term.write_line(&processed));
        }
    }

    fn push(&mut self, piece: &str) {
        if self.write_error.is_some() {
            return;
        }
        self.pending_line.push_str(piece);
        while let Some(nl) = self.pending_line.find('\n') {
            let line: String = self.pending_line.drain(..nl).collect();
            self.pending_line.drain(..1);
            self.flush_line(&line);
            if self.write_error.is_some() {
                self.pending_line.clear();
                return;
            }
        }
    }

    fn finish(&mut self) {
        if !self.pending_line.is_empty() {
            let tail = std::mem::take(&mut self.pending_line);
            self.flush_line(&tail);
        }
    }
}

/// Run a single-turn text or multimodal chat prompt against `Yowie-2B`.
pub async fn run_chat(args: &[String]) -> yowie_engine::Result<()> {
    let mut model_path = PathBuf::from(DEFAULT_MODEL_PATH);
    let mut image_path: Option<PathBuf> = None;
    let mut json_out = false;
    let mut prompt_parts: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => model_path = PathBuf::from(flag_value(args, &mut i, "--model")?),
            "--image" => image_path = Some(PathBuf::from(flag_value(args, &mut i, "--image")?)),
            "--json" => {
                json_out = true;
                i += 1;
            }
            other if other.starts_with("--") => {
                return Err(yowie_engine::Error::InvalidArgument(format!(
                    "unknown option {other:?}"
                )));
            }
            other => {
                prompt_parts.push(other.to_owned());
                i += 1;
            }
        }
    }

    let prompt = prompt_parts.join(" ");
    if prompt.is_empty() {
        return Err(yowie_engine::Error::InvalidArgument(
            "prompt cannot be empty".into(),
        ));
    }
    let img_bytes = match &image_path {
        Some(p) => Some(tokio::fs::read(p).await?),
        None => None,
    };

    let (dev, active_depth, vision_loaded, report) =
        tokio::task::spawn_blocking(move || -> yowie_engine::Result<_> {
            let mut engine = YowieEngine::open(&model_path)?;
            let params = SamplingParams::default();
            let is_tty = Term::stdout().is_term();
            let use_rich = !json_out && is_tty;
            let mut rich = use_rich.then(TerminalStreamer::new);
            let mut stdout = std::io::stdout();
            let write_error = std::cell::RefCell::new(None::<std::io::Error>);

            let on_piece = |piece: &str| {
                let write_idle = write_error.borrow().is_none();
                match rich.as_mut() {
                    Some(streamer) => streamer.push(piece),
                    None if !json_out && write_idle => {
                        if let Err(e) = write!(stdout, "{piece}").and_then(|()| stdout.flush()) {
                            *write_error.borrow_mut() = Some(e);
                        }
                    }
                    None => {}
                }
            };
            let report = if let Some(bytes) = img_bytes.as_deref() {
                engine.generate_multimodal_streaming(bytes, &prompt, params, on_piece)?
            } else {
                let formatted = YowieEngine::format_chat_prompt(&prompt);
                let ids = engine.encode_text(&formatted)?;
                engine.generate_ids_streaming(&ids, params, on_piece)?
            };
            if let Some(streamer) = rich.as_mut() {
                streamer.finish();
                if let Some(e) = streamer.take_error() {
                    *write_error.borrow_mut() = Some(e);
                }
            } else if !json_out && write_error.borrow().is_none() {
                // Not `println!()`: that panics on EPIPE when stdout is piped to `head`.
                if let Err(e) = writeln!(stdout) {
                    *write_error.borrow_mut() = Some(e);
                }
            }
            // A closed pipe (`| head`) is not an error worth a noisy failure: exit quietly.
            // Other write failures propagate as I/O errors. Generation itself cannot be
            // aborted from the streaming callback, so it runs to completion with writes
            // suppressed after the first failure.
            if let Some(e) = write_error.into_inner()
                && e.kind() != std::io::ErrorKind::BrokenPipe
            {
                return Err(e.into());
            }
            Ok((
                engine.device_name(),
                engine.loop_depth(),
                engine.vision_loaded(),
                report,
            ))
        })
        .await
        .map_err(|e| yowie_engine::Error::InvalidArgument(format!("yowie join: {e}")))??;

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "model": "yowie-2b",
                "device": dev,
                "loop_depth": active_depth,
                "vision_loaded": vision_loaded,
                "report": report,
            }))?
        );
    } else {
        eprintln!(
            "[{} | Yowie-2B LT2={} vision_resident={} | prefill: {:.1} ms ({} tok, {:.0} tok/s) | decode: {:.1} tok/s ({:.1} ms, {} tok) | ngram_accepted={}]",
            dev,
            active_depth,
            vision_loaded,
            report.prefill_ms,
            report.prompt_tokens,
            report.prefill_tok_per_s,
            report.decode_tok_per_s,
            report.decode_ms,
            report.generated_tokens,
            report.ngram_accepted_tokens,
        );
    }
    Ok(())
}

/// Evaluate a `TypeSafe` System One JSON request from the CLI (text or multimodal).
pub async fn run_system_one(args: &[String]) -> yowie_engine::Result<()> {
    let mut model_path = PathBuf::from(DEFAULT_MODEL_PATH);
    let mut image_path: Option<PathBuf> = None;
    let mut payload_arg: Option<String> = None;

    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--model" => model_path = PathBuf::from(flag_value(args, &mut idx, "--model")?),
            "--image" => image_path = Some(PathBuf::from(flag_value(args, &mut idx, "--image")?)),
            other if other.starts_with("--") => {
                return Err(yowie_engine::Error::InvalidArgument(format!(
                    "unknown option {other:?}"
                )));
            }
            other => {
                if payload_arg.is_some() {
                    return Err(yowie_engine::Error::InvalidArgument(format!(
                        "unexpected extra argument {other:?}"
                    )));
                }
                payload_arg = Some(other.to_owned());
                idx += 1;
            }
        }
    }
    let raw = match payload_arg.as_deref() {
        Some(arg) if let Some(path) = arg.strip_prefix('@') => std::fs::read_to_string(path)?,
        Some(arg) => arg.to_owned(),
        None => {
            return Err(yowie_engine::Error::InvalidArgument(
                "usage: yowie systemone [--model PATH] [--image PATH] <json|@file>".into(),
            ));
        }
    };
    let mut req: yowie_engine::system_one::SystemOneRequest = serde_json::from_str(&raw)?;
    if let Some(img) = image_path {
        req.images.push(std::fs::read(img)?);
    }
    let resp = tokio::task::spawn_blocking(move || -> yowie_engine::Result<_> {
        let mut engine = YowieEngine::open(&model_path)?;
        engine.system_one(&req)
    })
    .await
    .map_err(|e| yowie_engine::Error::InvalidArgument(format!("yowie systemone join: {e}")))??;
    println!("{}", serde_json::to_string_pretty(&resp)?);
    Ok(())
}

/// Compute an L2-normalized 2048d multimodal embedding from the CLI.
pub async fn run_embed(args: &[String]) -> yowie_engine::Result<()> {
    let mut model_path = PathBuf::from(DEFAULT_MODEL_PATH);
    let mut image_path: Option<PathBuf> = None;
    let mut text_parts: Vec<String> = Vec::new();

    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--model" => model_path = PathBuf::from(flag_value(args, &mut idx, "--model")?),
            "--image" => image_path = Some(PathBuf::from(flag_value(args, &mut idx, "--image")?)),
            other if other.starts_with("--") => {
                return Err(yowie_engine::Error::InvalidArgument(format!(
                    "unknown option {other:?}"
                )));
            }
            other => {
                text_parts.push(other.to_owned());
                idx += 1;
            }
        }
    }
    let text = text_parts.join(" ");
    let images = match image_path {
        Some(p) => vec![tokio::fs::read(p).await?],
        None => Vec::new(),
    };
    let vec = tokio::task::spawn_blocking(move || -> yowie_engine::Result<Vec<f32>> {
        let mut engine = YowieEngine::open(&model_path)?;
        engine.embed(&text, &images, WIDTH)
    })
    .await
    .map_err(|e| yowie_engine::Error::InvalidArgument(format!("yowie embed join: {e}")))??;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "model": "yowie-2b",
            "dim": vec.len(),
            "embedding": vec,
        }))?
    );
    Ok(())
}
