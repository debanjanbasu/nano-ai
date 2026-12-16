use yowie_engine::model::{GenerationReport, MAX_CONTEXT_TOKENS};

pub(super) fn find_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops.iter().filter_map(|s| text.find(s.as_str())).min()
}

pub(super) enum Drain {
    Piece(String),
    Closed,
    /// Client sent more bytes (pipelined next request);
    /// buffered by `reader`, not a disconnect. Stop probing:
    /// buffered bytes would make every later probe ready.
    Data,
    Gone,
}

/// Incremental stop-sequence scanner for streamed pieces.
///
/// `pending` only ever holds the un-emitted suffix: at most `hold`
/// (longest stop - 1) bytes remain after each `feed`, so each piece scans
/// only itself plus that overlap tail — never the whole output so far —
/// and the retained tail is drained in place rather than copied.
pub(super) struct StopScanner {
    stops: Vec<String>,
    hold: usize,
    pending: String,
}

impl StopScanner {
    pub(super) fn new(stops: Vec<String>) -> Self {
        let hold = stops
            .iter()
            .map(String::len)
            .max()
            .unwrap_or(0)
            .saturating_sub(1);
        Self {
            stops,
            hold,
            pending: String::new(),
        }
    }

    /// Feed one piece; returns text safe to emit now (everything except a
    /// suffix that could still grow into a stop sequence) and whether a
    /// stop sequence was hit. On a hit the returned text ends before the
    /// stop and anything after it is discarded.
    pub(super) fn feed(&mut self, piece: &str) -> (String, bool) {
        self.pending.push_str(piece);
        if let Some(pos) = find_stop(&self.pending, &self.stops) {
            let emit = self.pending.get(..pos).unwrap_or_default().to_owned();
            self.pending.clear();
            return (emit, true);
        }
        let mut split = self.pending.len().saturating_sub(self.hold);
        while split > 0 && !self.pending.is_char_boundary(split) {
            split -= 1;
        }
        (self.pending.drain(..split).collect(), false)
    }

    /// Remaining held-back tail once generation ends without a stop.
    pub(super) fn finish(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

pub(super) fn trim_stops(text: &str, stops: &[String]) -> (String, bool) {
    find_stop(text, stops).map_or_else(
        || (text.to_owned(), false),
        |pos| (text.get(..pos).unwrap_or(text).to_owned(), true),
    )
}

/// The completion ended by hitting its token cap (client `max_tokens` or the
/// context window) rather than EOS or a stop sequence — the one condition
/// both chat paths map to `OpenAI` `finish_reason: "length"`.
pub(super) const fn hit_length_cap(rep: &GenerationReport, max_new_tokens: usize) -> bool {
    rep.generated_tokens >= max_new_tokens
        || rep.prompt_tokens + rep.generated_tokens >= MAX_CONTEXT_TOKENS
}

pub(super) fn build_chat_json(
    content: &str,
    report: &GenerationReport,
    finish_reason: &str,
) -> serde_json::Value {
    let mut msg = serde_json::json!({
        "role": "assistant",
        "content": content,
    });
    if let Some(ref r) = report.reasoning_text {
        msg["reasoning_content"] = serde_json::Value::String(r.clone());
    }
    serde_json::json!({
        "id": "chatcmpl-yowie2b",
        "object": "chat.completion",
        "model": "yowie-2b",
        "choices": [{
            "index": 0,
            "message": msg,
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": report.prompt_tokens,
            "completion_tokens": report.generated_tokens,
            "total_tokens": report.prompt_tokens + report.generated_tokens,
        },
        "telemetry": {
            "prefill_ms": (report.prefill_ms * 10.0).round() / 10.0,
            "decode_ms": (report.decode_ms * 10.0).round() / 10.0,
            "prefill_tok_per_s": (report.prefill_tok_per_s * 10.0).round() / 10.0,
            "decode_tok_per_s": (report.decode_tok_per_s * 10.0).round() / 10.0,
            "cached_prefix_tokens": report.cached_prefix_tokens,
            "ngram_accepted_tokens": report.ngram_accepted_tokens,
        },
    })
}

pub(super) fn format_sse_chunk(delta: &serde_json::Value, finish_reason: Option<&str>) -> String {
    let chunk = serde_json::json!({
        "id": "chatcmpl-yowie2b",
        "object": "chat.completion.chunk",
        "model": "yowie-2b",
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    });
    format!("data: {chunk}\n\n")
}
