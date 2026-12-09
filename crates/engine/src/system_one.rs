//! `TypeSafe` System One decision engine (`POST /v1/systemone`) and Matryoshka Multimodal
//! Embeddings (`POST /v1/embeddings`) for `Yowie-2B`.
//!
//! Uses `Yowie-2B`'s native `systemone_visible_v1` `J`-slot + direct `[256, 2048]`
//! `DecisionHead` combined with `Yowie-2B`'s swappable System One `LoRA` (`Region "aux"`).

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::Error;

pub const SYSTEM_ONE_MAX_OPTIONS: usize = 255;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SystemOneRequest {
    #[serde(default = "default_system_one_model")]
    pub model: String,
    pub state: Value,
    pub questions: BTreeMap<String, SystemOneQuestion>,
    /// Optional raw image bytes (base64 or local path handled by server/CLI) for multimodal state.
    #[serde(skip)]
    pub images: Vec<Vec<u8>>,
}

fn default_system_one_model() -> String {
    "yowie-2b-systemone".into()
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SystemOneQuestion {
    Noul {
        #[serde(default)]
        instructions: Option<Value>,
        #[serde(default)]
        criteria: Option<BTreeMap<String, Value>>,
    },
    Choice {
        #[serde(default)]
        instructions: Option<Value>,
        criteria: BTreeMap<String, Value>,
    },
    Score {
        #[serde(default)]
        instructions: Option<Value>,
        criteria: Vec<Value>,
    },
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SystemOneAnswer {
    Noul {
        noul: f64,
    },
    Choice {
        choice: String,
        confidence: f64,
        probabilities: BTreeMap<String, f64>,
    },
    Score {
        score: f64,
        confidence: f64,
        legend: BTreeMap<String, String>,
        probabilities: BTreeMap<String, f64>,
    },
}

#[derive(Clone, Debug, Serialize)]
pub struct SystemOneUsage {
    pub input_tokens: usize,
    pub output_tokens: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct SystemOneResponse {
    pub model: String,
    pub answers: BTreeMap<String, SystemOneAnswer>,
    pub usage: SystemOneUsage,
    pub latency_ms: f64,
    /// `"lm_head_lora"` / `"lm_head"` for native single-pass option-logit readout, or
    /// `"decision_head_lora"` / `"decision_head"` when using a `DecisionHead` in `Region "aux"`.
    pub mode: String,
}

/// Prepared internal representation of one question for either `PointerHead` or fallback scoring.
pub(crate) struct PreparedQuestion {
    pub id: String,
    pub kind: QuestionKind,
    pub instructions: String,
    pub keys: Vec<String>,
    pub options: Vec<String>,
    pub legend: BTreeMap<String, String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QuestionKind {
    Noul,
    Choice,
    Score,
}

/// Flatten arbitrary JSON (`string | object | array | scalar | null`) into labeled text matching
/// `jaredpalmer/kev`'s `render()` format.
#[must_use]
pub fn render_json_content(val: &Value, indent: usize) -> String {
    let pad = "  ".repeat(indent);
    match val {
        Value::Null => String::new(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        Value::Array(items) => items
            .iter()
            .map(|x| {
                let rendered = render_json_content(x, indent + 1);
                format!("{pad}- {}", rendered.trim_start())
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Object(map) => map
            .iter()
            .map(|(k, v)| match v {
                Value::Object(_) | Value::Array(_) => {
                    format!("{pad}{k}:\n{}", render_json_content(v, indent + 1))
                }
                _ => format!("{pad}{k}: {}", render_json_content(v, 0)),
            })
            .collect::<Vec<_>>()
            .join("\n"),
    }
}

fn option_text(name: &str, desc: Option<&Value>) -> String {
    match desc {
        None | Some(Value::Null) => name.to_owned(),
        Some(Value::String(s)) if s.is_empty() => name.to_owned(),
        Some(v) => format!("{name}: {}", render_json_content(v, 0)),
    }
}

/// Validate and normalize a `SystemOneRequest` into rendered state + prepared questions.
pub(crate) fn prepare_request(
    req: &SystemOneRequest,
) -> crate::Result<(String, Vec<PreparedQuestion>)> {
    if req.questions.is_empty() {
        return Err(Error::InvalidArgument(
            "system_one request must contain at least one question".into(),
        ));
    }
    let state_text = render_json_content(&req.state, 0);
    let mut prepared = Vec::with_capacity(req.questions.len());
    for (qid, q) in &req.questions {
        match q {
            SystemOneQuestion::Noul {
                instructions,
                criteria,
            } => {
                let instr = instructions
                    .as_ref()
                    .map_or_else(String::new, |v| render_json_content(v, 0));
                let no_text = option_text("no", criteria.as_ref().and_then(|c| c.get("false")));
                let yes_text = option_text("yes", criteria.as_ref().and_then(|c| c.get("true")));
                prepared.push(PreparedQuestion {
                    id: qid.clone(),
                    kind: QuestionKind::Noul,
                    instructions: instr,
                    keys: vec!["false".into(), "true".into()],
                    options: vec![no_text, yes_text],
                    legend: BTreeMap::new(),
                });
            }
            SystemOneQuestion::Choice {
                instructions,
                criteria,
            } => {
                if criteria.is_empty() || criteria.len() > SYSTEM_ONE_MAX_OPTIONS {
                    return Err(Error::InvalidArgument(format!(
                        "choice question '{qid}' must have 1..={SYSTEM_ONE_MAX_OPTIONS} options"
                    )));
                }
                let instr = instructions
                    .as_ref()
                    .map_or_else(String::new, |v| render_json_content(v, 0));
                let keys: Vec<String> = criteria.keys().cloned().collect();
                let options: Vec<String> = criteria
                    .iter()
                    .map(|(k, v)| option_text(k, Some(v)))
                    .collect();
                prepared.push(PreparedQuestion {
                    id: qid.clone(),
                    kind: QuestionKind::Choice,
                    instructions: instr,
                    keys,
                    options,
                    legend: BTreeMap::new(),
                });
            }
            SystemOneQuestion::Score {
                instructions,
                criteria,
            } => {
                if criteria.is_empty() || criteria.len() > SYSTEM_ONE_MAX_OPTIONS {
                    return Err(Error::InvalidArgument(format!(
                        "score question '{qid}' must have 1..={SYSTEM_ONE_MAX_OPTIONS} levels"
                    )));
                }
                let instr = instructions
                    .as_ref()
                    .map_or_else(String::new, |v| render_json_content(v, 0));
                let keys: Vec<String> = (0..criteria.len()).map(|i| i.to_string()).collect();
                let options: Vec<String> = criteria
                    .iter()
                    .map(|v| render_json_content(v, 0))
                    .collect();
                let legend: BTreeMap<String, String> = keys
                    .iter()
                    .cloned()
                    .zip(options.iter().cloned())
                    .collect();
                prepared.push(PreparedQuestion {
                    id: qid.clone(),
                    kind: QuestionKind::Score,
                    instructions: instr,
                    keys,
                    options,
                    legend,
                });
            }
        }
    }
    Ok((state_text, prepared))
}

fn normalize_probs(p: &[f32]) -> Vec<f64> {
    let sum: f64 = p.iter().map(|&x| f64::from(x.max(0.0))).sum();
    if sum > 0.0 && sum.is_finite() {
        p.iter().map(|&x| f64::from(x.max(0.0)) / sum).collect()
    } else {
        vec![1.0 / p.len().max(1) as f64; p.len()]
    }
}

/// `TypeSafe` `choice` confidence: `(p_max - 1/K) / (1 - 1/K)` (0 at uniform, 1 at certainty).
#[must_use]
pub fn choice_confidence(probs: &[f32]) -> f64 {
    let k = probs.len();
    if k <= 1 {
        return 1.0;
    }
    let p = normalize_probs(probs);
    let p_max = p.iter().copied().fold(0.0_f64, f64::max);
    let inv_k = 1.0 / k as f64;
    ((p_max - inv_k) / (1.0 - inv_k)).clamp(0.0, 1.0)
}

/// `TypeSafe` `score` confidence: `max(0, 1 - E|level - mode| / D)`, where `D` is the mean absolute
/// deviation of a uniform distribution over `0..L` around `(L-1)/2`.
#[must_use]
pub fn score_confidence(probs: &[f32]) -> f64 {
    let l = probs.len();
    if l <= 1 {
        return 1.0;
    }
    let p = normalize_probs(probs);
    let mut mode = 0_usize;
    let mut mode_p = -1.0_f64;
    for (i, &pi) in p.iter().enumerate() {
        if pi > mode_p {
            mode_p = pi;
            mode = i;
        }
    }
    let mid = (l - 1) as f64 / 2.0;
    let d: f64 = (0..l).map(|i| (i as f64 - mid).abs()).sum::<f64>() / l as f64;
    if d <= 0.0 {
        return 1.0;
    }
    let mad: f64 = p
        .iter()
        .enumerate()
        .map(|(i, &pi)| pi * (i as f64 - mode as f64).abs())
        .sum();
    (1.0 - mad / d).clamp(0.0, 1.0)
}

/// Round to 4 decimals per `TypeSafe`'s serialization tolerance (`255 * 0.00005 < 0.02`).
#[must_use]
pub fn round_prob(x: f64) -> f64 {
    (x * 10_000.0).round() / 10_000.0
}

/// Single-token ASCII option labels for native `lm_head` single-pass System One readout (`<= 62` options).
const LM_HEAD_CHOICE_LABELS: &[u8; 62] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

pub(crate) const SYSTEM_ONE_LM_HEAD_MAX_OPTIONS: usize = LM_HEAD_CHOICE_LABELS.len();

/// Render a `(state, PreparedQuestion)` pair into an order-invariant single-pass prompt whose
/// first assistant token directly encodes the decision (`No`/`Yes`, `A..Z`, or `0..9`), returning
/// `(prompt_text, option_token_labels)` with one guaranteed single-token label per option.
///
/// Errors with [`Error::InvalidArgument`] when the question has more options than the native
/// `lm_head` readout has single-token ASCII labels for (the caller's
/// [`SYSTEM_ONE_LM_HEAD_MAX_OPTIONS`] guard makes this unreachable in the engine).
pub(crate) fn render_systemone_lm_head(
    state_text: &str,
    q: &PreparedQuestion,
) -> crate::Result<(String, Vec<String>)> {
    let mut out = String::new();
    if !state_text.is_empty() {
        let _ = writeln!(out, "Context:\n{state_text}\n");
    }
    match q.kind {
        QuestionKind::Noul => {
            if !q.instructions.is_empty() {
                let _ = writeln!(out, "Question: {}\n", q.instructions);
            }
            let has_custom = q.options.first().is_some_and(|s| s != "no")
                || q.options.get(1).is_some_and(|s| s != "yes");
            if has_custom {
                if let Some(no_opt) = q.options.first() {
                    let _ = writeln!(out, "No: {no_opt}");
                }
                if let Some(yes_opt) = q.options.get(1) {
                    let _ = writeln!(out, "Yes: {yes_opt}");
                }
                out.push('\n');
            }
            out.push_str("Answer with ONLY Yes or No.");
            Ok((out, vec!["No".into(), "Yes".into()]))
        }
        QuestionKind::Score => {
            if !q.instructions.is_empty() {
                let _ = writeln!(out, "{}\n", q.instructions);
            }
            if q.options.len() > LM_HEAD_CHOICE_LABELS.len() {
                return Err(Error::InvalidArgument(format!(
                    "score question has {} options, but the native lm_head readout supports at \
                     most {} single-token labels",
                    q.options.len(),
                    LM_HEAD_CHOICE_LABELS.len()
                )));
            }
            let labels: Vec<String> = if q.options.len() <= 10 {
                (0..q.options.len()).map(|i| i.to_string()).collect()
            } else {
                (0..q.options.len())
                    .map(|i| (LM_HEAD_CHOICE_LABELS[i] as char).to_string())
                    .collect()
            };
            out.push_str("Scale:\n");
            for (lbl, desc) in labels.iter().zip(&q.options) {
                let _ = writeln!(out, "{lbl}: {desc}");
            }
            out.push_str("\nReply with ONLY the single score label.");
            Ok((out, labels))
        }
        QuestionKind::Choice => {
            if !q.instructions.is_empty() {
                let _ = writeln!(out, "{}\n", q.instructions);
            }
            if q.options.len() > LM_HEAD_CHOICE_LABELS.len() {
                return Err(Error::InvalidArgument(format!(
                    "choice question has {} options, but the native lm_head readout supports at \
                     most {} single-token labels",
                    q.options.len(),
                    LM_HEAD_CHOICE_LABELS.len()
                )));
            }
            let labels: Vec<String> = (0..q.options.len())
                .map(|i| (LM_HEAD_CHOICE_LABELS[i] as char).to_string())
                .collect();
            out.push_str("Options:\n");
            for (lbl, opt) in labels.iter().zip(&q.options) {
                let _ = writeln!(out, "{lbl}. {opt}");
            }
            out.push_str("\nReply with ONLY the single option letter.");
            Ok((out, labels))
        }
    }
}

/// Numerically-stable softmax over option logits.
#[must_use]
pub(crate) fn softmax_logits(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f64> = logits.iter().map(|&l| f64::from(l - max_l).exp()).collect();
    let sum: f64 = exps.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        exps.into_iter().map(|e| (e / sum) as f32).collect()
    } else {
        vec![1.0 / logits.len() as f32; logits.len()]
    }
}

/// Render a `(state, PreparedQuestion)` pair into `Yowie-2B`'s exact
/// `systemone_visible_v1` prompt format (`runtime_sources/decision_protocol.py`).
#[must_use]
pub(crate) fn render_systemone_visible_v1(state_text: &str, q: &PreparedQuestion) -> String {
    let kind_str = match q.kind {
        QuestionKind::Noul => "noul",
        QuestionKind::Choice => "choice",
        QuestionKind::Score => "score",
    };
    let ctx = if state_text.is_empty() {
        q.instructions.as_str()
    } else {
        state_text
    };
    let mut out = format!(
        "Evaluate the candidates using the context and instructions.\nContext:\n{ctx}\nDecision type: {kind_str}\nInstructions:\n{}\nCandidates:\n",
        q.instructions
    );
    for (idx, (key, desc)) in q.keys.iter().zip(&q.options).enumerate() {
        if q.kind == QuestionKind::Choice {
            let k_json = serde_json::to_string(key).unwrap_or_else(|_| format!("\"{key}\""));
            let d_json = serde_json::to_string(desc).unwrap_or_else(|_| format!("\"{desc}\""));
            let _ = writeln!(out, "{idx}: id={k_json} description={d_json}");
        } else {
            let d_json = serde_json::to_string(desc).unwrap_or_else(|_| format!("\"{desc}\""));
            let _ = writeln!(out, "{idx}: {d_json}");
        }
    }
    out.trim_end_matches('\n').to_owned()
}

pub(crate) fn build_answer(q: &PreparedQuestion, probs: &[f32]) -> SystemOneAnswer {
    let norm = normalize_probs(probs);
    match q.kind {
        QuestionKind::Noul => SystemOneAnswer::Noul {
            noul: round_prob(*norm.get(1).unwrap_or(&0.5)),
        },
        QuestionKind::Choice => {
            let mut best_idx = 0_usize;
            let mut best_p = -1.0_f64;
            let mut dist = BTreeMap::new();
            for (i, (k, &p)) in q.keys.iter().zip(&norm).enumerate() {
                if p > best_p {
                    best_p = p;
                    best_idx = i;
                }
                dist.insert(k.clone(), round_prob(p));
            }
            SystemOneAnswer::Choice {
                choice: q.keys[best_idx].clone(),
                confidence: round_prob(choice_confidence(probs)),
                probabilities: dist,
            }
        }
        QuestionKind::Score => {
            let expected: f64 = norm
                .iter()
                .enumerate()
                .map(|(i, &pi)| i as f64 * pi)
                .sum();
            let dist: BTreeMap<String, f64> = q
                .keys
                .iter()
                .cloned()
                .zip(norm.iter().map(|&p| round_prob(p)))
                .collect();
            SystemOneAnswer::Score {
                score: round_prob(expected),
                confidence: round_prob(score_confidence(probs)),
                legend: q.legend.clone(),
                probabilities: dist,
            }
        }
    }
}
