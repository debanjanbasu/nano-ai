use nano_engine::model::{MAX_CONTEXT_TOKENS, NanoEngine};
use nano_engine::sampler::SamplingParams;

/// Generation cap when the client sends no valid `max_tokens`: without it a
/// prompt whose completion never emits EOS runs to the full context window
/// (measured >14k tokens / >230 s on some MATH-500 prompts), so clients time
/// out while the server is still generating.
pub(super) const DEFAULT_MAX_NEW_TOKENS: usize = 8192;

/// Decode standard base64 (ignoring ASCII whitespace) for inline `data:image/...;base64,...` URIs.
pub(super) fn decode_base64(input: &str) -> Result<Vec<u8>, &'static str> {
    const fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    }
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    let mut out = Vec::with_capacity((clean.len() * 3) / 4);
    let mut buf = 0_u32;
    let mut bits = 0_u32;
    for b in clean {
        if b == b'=' {
            break;
        }
        let v = val(b).ok_or("invalid base64 character")?;
        buf = (buf << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
            buf &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

pub(super) fn extract_data_uri_image(url: &str) -> Result<Vec<u8>, &'static str> {
    if let Some((_, b64)) = url.split_once(";base64,") {
        decode_base64(b64)
    } else {
        decode_base64(url)
    }
}

/// Pull inline base64 image URLs out of a request body's `image` / `images` fields.
pub(super) fn inline_image_urls(v: &serde_json::Value) -> Result<Vec<String>, &'static str> {
    let mut out = Vec::new();
    if let Some(s) = v.get("image") {
        let url = s
            .as_str()
            .ok_or("`image` must be a base64 data URI string")?;
        out.push(url.to_owned());
    }
    if let Some(images) = v.get("images") {
        let arr = images.as_array().ok_or("`images` must be an array")?;
        for item in arr {
            let url = item
                .as_str()
                .ok_or("each entry in `images` must be a base64 data URI string")?;
            out.push(url.to_owned());
        }
    }
    Ok(out)
}

#[cfg(test)]
/// Pull inline base64 images out of a request body's `image` / `images` fields.
pub(super) fn extract_inline_images(v: &serde_json::Value) -> Result<Vec<Vec<u8>>, &'static str> {
    inline_image_urls(v)?
        .iter()
        .map(|u| extract_data_uri_image(u))
        .collect()
}

/// Async twin of `extract_inline_images`: the base64 decode runs on the blocking
/// pool so a large inline image never stalls the async runtime's workers.
pub(super) async fn decode_inline_images_async(
    v: &serde_json::Value,
) -> Result<Vec<Vec<u8>>, &'static str> {
    let urls = inline_image_urls(v)?;
    tokio::task::spawn_blocking(move || urls.iter().map(|u| extract_data_uri_image(u)).collect())
        .await
        .unwrap_or(Err("image decode task failed"))
}

pub(super) fn nonneg_int(v: &serde_json::Value) -> Option<u64> {
    v.as_u64().or_else(|| {
        v.as_f64()
            .filter(|f| f.is_finite() && *f >= 0.0 && f.fract() == 0.0)
            .map(|f| f as u64)
    })
}

pub(super) struct ChatInput {
    pub(super) formatted_prompt: String,
    pub(super) image_bytes: Option<Vec<u8>>,
    pub(super) stream: bool,
    pub(super) params: SamplingParams,
    pub(super) stops: Vec<String>,
}

pub(super) fn parse_chat_body(body: &[u8]) -> Result<ChatInput, &'static str> {
    let v: serde_json::Value = serde_json::from_slice(body).map_err(|_| "invalid JSON body")?;
    let msgs = v
        .get("messages")
        .and_then(serde_json::Value::as_array)
        .ok_or("missing `messages` array")?;

    let mut messages: Vec<(String, String)> = Vec::new();
    let mut image_bytes: Option<Vec<u8>> = None;

    for m in msgs {
        let role = m
            .get("role")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("user");
        let mut content = String::new();
        match m.get("content") {
            Some(serde_json::Value::String(s)) => content.push_str(s),
            Some(serde_json::Value::Array(items)) => {
                for item in items {
                    let kind = item
                        .get("type")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("");
                    if kind == "text"
                        && let Some(t) = item.get("text").and_then(serde_json::Value::as_str)
                    {
                        if !content.is_empty() {
                            content.push('\n');
                        }
                        content.push_str(t);
                    } else if kind == "image_url" {
                        let url = item
                            .get("image_url")
                            .and_then(|u| u.get("url").or(Some(u)))
                            .and_then(serde_json::Value::as_str)
                            .ok_or("image_url item requires a `url`")?;
                        if image_bytes.is_some() {
                            return Err("only one image supported");
                        }
                        image_bytes = Some(extract_data_uri_image(url)?);
                    }
                }
            }
            _ => {}
        }
        messages.push((role.to_owned(), content));
    }
    if image_bytes.is_none()
        && messages
            .iter()
            .filter(|(role, _)| role == "user")
            .all(|(_, p)| p.trim().is_empty())
    {
        return Err("prompt cannot be empty");
    }
    let formatted = NanoEngine::format_chat_messages(&messages, None);

    // Honor a valid positive `max_tokens` / `max_completion_tokens` (the
    // latter wins); anything else (absent, zero, negative, non-integer)
    // falls back to DEFAULT_MAX_NEW_TOKENS so a completion that never
    // emits EOS terminates as `length` instead of running to context-full.
    let mut params = SamplingParams {
        max_new_tokens: v
            .get("max_completion_tokens")
            .or_else(|| v.get("max_tokens"))
            .and_then(nonneg_int)
            .filter(|&n| n > 0)
            .map_or(DEFAULT_MAX_NEW_TOKENS, |n| {
                (n as usize).min(MAX_CONTEXT_TOKENS)
            }),
        ..SamplingParams::default()
    };
    let greedy = if let Some(tv) = v.get("temperature") {
        let t = tv
            .as_f64()
            .filter(|t| *t >= 0.0)
            .ok_or("`temperature` must be a non-negative number")?;
        let t = t as f32;
        if !t.is_finite() {
            return Err("`temperature` must be a non-negative number");
        }
        params.temperature = t;
        t <= 0.0
    } else {
        false
    };
    if let Some(pv) = v.get("top_p") {
        let p = pv
            .as_f64()
            .filter(|p| p.is_finite() && *p > 0.0 && *p <= 1.0)
            .ok_or("`top_p` must be a number in (0, 1]")?;
        params.top_p = p as f32;
    }
    if let Some(kv) = v.get("top_k") {
        params.top_k = nonneg_int(kv).ok_or("`top_k` must be a non-negative integer")? as usize;
    }
    if let Some(mv) = v.get("min_p") {
        let p = mv
            .as_f64()
            .filter(|p| p.is_finite() && *p >= 0.0 && *p <= 1.0)
            .ok_or("`min_p` must be a number in [0, 1]")?;
        params.min_p = p as f32;
    }
    if let Some(rv) = v.get("repetition_penalty") {
        let p = rv
            .as_f64()
            .filter(|p| *p > 0.0)
            .ok_or("`repetition_penalty` must be a positive number")?;
        let p = p as f32;
        if !p.is_finite() {
            return Err("`repetition_penalty` must be a positive number");
        }
        params.repetition_penalty = p;
    }
    if let Some(sv) = v.get("seed") {
        params.seed = nonneg_int(sv).ok_or("`seed` must be a non-negative integer")?;
    }
    if greedy {
        params.top_k = 1;
    }
    let stream = v
        .get("stream")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let stops = match v.get("stop") {
        Some(serde_json::Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_str().filter(|s| !s.is_empty()).map(ToOwned::to_owned))
            .collect(),
        _ => Vec::new(),
    };

    Ok(ChatInput {
        formatted_prompt: formatted,
        image_bytes,
        stream,
        params,
        stops,
    })
}

pub(super) fn parse_dimensions(v: &serde_json::Value) -> Result<usize, &'static str> {
    v.get("dimensions").map_or(Ok(2048), |d| {
        let n = d.as_u64().or_else(|| {
            d.as_f64()
                .filter(|f| f.is_finite() && *f >= 0.0 && f.fract() == 0.0)
                .map(|f| f as u64)
        });
        match n {
            Some(n) if (64..=2048).contains(&n) => Ok(n as usize),
            _ => Err("`dimensions` must be an integer between 64 and 2048"),
        }
    })
}

/// Embeddings require an `input` string; absent or non-string is a 400.
pub(super) fn parse_embedding_input(v: &serde_json::Value) -> Result<String, &'static str> {
    match v.get("input") {
        Some(serde_json::Value::String(s)) => Ok(s.clone()),
        Some(_) => Err("`input` must be a string"),
        None => Err("`input` is required"),
    }
}
