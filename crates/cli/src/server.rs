//! OpenAI-compatible HTTP/1.1 inference server for **`Yowie-2B`**:
//! - `GET  /health`
//! - `GET  /v1/models`
//! - `POST /v1/chat/completions` (streaming SSE & non-streaming JSON, text + base64 images)
//! - `POST /v1/systemone` (`TypeSafe` Choice/Noul/Score decisions with lazy System One `LoRA`)
//! - `POST /v1/embeddings` (Matryoshka `64..=2048d` multimodal embeddings)

use std::fmt::Write as _;
use std::path::PathBuf;

use console::Style;
use nano_engine::model::{AsyncEngineHandle, GenerationReport, NanoEngine};
use nano_engine::sampler::SamplingParams;
use nano_engine::system_one::SystemOneRequest;

use super::{DEFAULT_CHAT_MAX_TOKENS, DEFAULT_MODEL_PATH};

const MAX_HTTP_HEADER_LINE_BYTES: usize = 8 * 1024;
const MAX_HTTP_HEADERS: usize = 64;
const MAX_HTTP_BODY_BYTES: usize = 32 * 1024 * 1024;
const MAX_COMPLETION_TOKENS: usize = 32_768;

struct HttpRequest {
    method: String,
    path: String,
    accept_encoding: String,
    keep_alive: bool,
    body: Vec<u8>,
}

fn decode_request_body(body: Vec<u8>, content_encoding: &str) -> std::io::Result<Vec<u8>> {
    let enc = content_encoding.trim();
    if enc.is_empty() || enc.eq_ignore_ascii_case("identity") {
        return Ok(body);
    }
    let dict = if enc.eq_ignore_ascii_case("zstd-dict") {
        nano_engine::artifact::http_zstd_dict()
    } else if enc.eq_ignore_ascii_case("zstd") {
        &[]
    } else {
        return Ok(body);
    };
    nano_engine::artifact::zstd_decompress_with_dict(&body, dict, MAX_HTTP_BODY_BYTES)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))
}

fn encoding_acceptable(accept_encoding: &str, target: &str) -> bool {
    accept_encoding.split(',').any(|part| {
        let mut segments = part.split(';');
        let Some(tok) = segments.next() else {
            return false;
        };
        if !tok.trim().eq_ignore_ascii_case(target) {
            return false;
        }
        for param in segments {
            if let Some((k, v)) = param.trim().split_once('=')
                && k.trim().eq_ignore_ascii_case("q")
                && v.trim().parse::<f64>().is_ok_and(|q| q <= 0.0)
            {
                return false;
            }
        }
        true
    })
}

fn encode_json_payload(
    body: &serde_json::Value,
    accept_encoding: &str,
) -> Result<(Vec<u8>, Option<&'static str>), serde_json::Error> {
    let payload = serde_json::to_vec(body)?;
    if encoding_acceptable(accept_encoding, "zstd-dict")
        && let Ok(compressed) = nano_engine::artifact::zstd_compress_with_dict(
            &payload,
            nano_engine::artifact::http_zstd_dict(),
            3,
        )
    {
        return Ok((compressed, Some("zstd-dict")));
    }
    if encoding_acceptable(accept_encoding, "zstd")
        && let Ok(compressed) = nano_engine::artifact::zstd_compress_with_dict(&payload, &[], 3)
    {
        return Ok((compressed, Some("zstd")));
    }
    Ok((payload, None))
}

async fn read_bounded_line<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
    buf: &mut String,
) -> std::io::Result<usize> {
    use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _};
    buf.clear();
    let mut limited = reader.take((MAX_HTTP_HEADER_LINE_BYTES + 1) as u64);
    let n = limited.read_line(buf).await?;
    if n > MAX_HTTP_HEADER_LINE_BYTES || (n == MAX_HTTP_HEADER_LINE_BYTES && !buf.ends_with('\n')) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "HTTP header line exceeds 8 KiB limit",
        ));
    }
    Ok(n)
}

/// A malformed request that should get an error response before the connection closes.
struct Rejected {
    status: &'static str,
    message: String,
}

enum ReadHttpError {
    /// Socket-level failure; the connection is dead, just close it.
    Io(std::io::Error),
    /// The request was rejected; answer with `status` and close.
    Rejected(Rejected),
}

impl From<std::io::Error> for ReadHttpError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Build a 500 response body with a client-safe message; the detailed
/// engine error is logged server-side only.
fn engine_error_body(e: &nano_engine::Error) -> serde_json::Value {
    eprintln!("engine error: {e}");
    serde_json::json!({"error": {"message": "internal engine error", "type": "server_error"}})
}

fn reject(status: &'static str, message: impl Into<String>) -> ReadHttpError {
    ReadHttpError::Rejected(Rejected {
        status,
        message: message.into(),
    })
}

/// Host header check against DNS rebinding: only loopback names/addresses
fn is_allowed_host(host: &str) -> bool {
    let host = host.trim();
    let name = match host.strip_prefix('[') {
        Some(rest) => match rest.split_once(']') {
            Some((inner, tail)) => {
                if !(tail.is_empty() || tail.starts_with(':')) {
                    return false;
                }
                inner
            }
            None => return false,
        },
        None => match host.split_once(':') {
            Some((name, port)) => {
                if port.is_empty() || !port.chars().all(|c| c.is_ascii_digit()) {
                    return false;
                }
                name
            }
            None => host,
        },
    };
    matches!(name, "127.0.0.1" | "::1" | "localhost")
}

/// Read one request from a buffered connection. The caller owns the `BufReader` so
/// keep-alive pipelining never loses prefetched bytes.
async fn read_http_request<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
) -> Result<Option<HttpRequest>, ReadHttpError> {
    use tokio::io::AsyncReadExt as _;
    let mut request_line = String::new();
    if read_bounded_line(reader, &mut request_line).await? == 0 {
        return Ok(None);
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_owned();
    let path = parts.next().unwrap_or_default().to_owned();
    let mut content_length: Option<usize> = None;
    let mut transfer_encoding = String::new();
    let mut accept_encoding = String::new();
    let mut content_encoding = String::new();
    let mut connection = String::new();
    let mut host_header: Option<String> = None;
    let mut header_count = 0_usize;
    let mut header_line = String::new();
    loop {
        if read_bounded_line(reader, &mut header_line).await? == 0
            || header_line == "\r\n"
            || header_line == "\n"
        {
            break;
        }
        header_count += 1;
        if header_count > MAX_HTTP_HEADERS {
            return Err(reject("400 Bad Request", "too many HTTP headers"));
        }
        if let Some((k, v)) = header_line.split_once(':') {
            let k = k.trim();
            let v = v.trim();
            if k.eq_ignore_ascii_case("content-length") {
                content_length = Some(v.parse().map_err(|_| {
                    reject("400 Bad Request", format!("invalid Content-Length {v:?}"))
                })?);
            } else if k.eq_ignore_ascii_case("transfer-encoding") {
                v.clone_into(&mut transfer_encoding);
            } else if k.eq_ignore_ascii_case("accept-encoding") {
                v.clone_into(&mut accept_encoding);
            } else if k.eq_ignore_ascii_case("content-encoding") {
                v.clone_into(&mut content_encoding);
            } else if k.eq_ignore_ascii_case("connection") {
                v.clone_into(&mut connection);
            } else if k.eq_ignore_ascii_case("host") {
                host_header = Some(v.to_owned());
            }
        }
    }
    if !transfer_encoding.is_empty() && !transfer_encoding.trim().eq_ignore_ascii_case("identity") {
        return Err(reject(
            "400 Bad Request",
            "Transfer-Encoding is not supported; send a Content-Length instead",
        ));
    }
    let content_length = content_length.unwrap_or(0);
    if content_length > MAX_HTTP_BODY_BYTES {
        return Err(reject(
            "413 Content Too Large",
            "HTTP request body exceeds 32 MiB limit",
        ));
    }
    let mut body = vec![0_u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body).await?;
    }
    let body = decode_request_body(body, &content_encoding)
        .map_err(|e| reject("400 Bad Request", format!("undecodable request body: {e}")))?;
    if let Some(host) = host_header.as_deref()
        && !is_allowed_host(host)
    {
        return Err(reject("403 Forbidden", "forbidden Host header"));
    }
    let keep_alive = !connection.eq_ignore_ascii_case("close");
    Ok(Some(HttpRequest {
        method,
        path,
        accept_encoding,
        keep_alive,
        body,
    }))
}

async fn write_json_response<W: tokio::io::AsyncWrite + Unpin>(
    stream: &mut W,
    status: &str,
    body: &serde_json::Value,
    accept_encoding: &str,
    keep_alive: bool,
) -> std::io::Result<()> {
    use tokio::io::AsyncWriteExt as _;
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let (status, payload, enc) = match encode_json_payload(body, accept_encoding) {
        Ok((payload, enc)) => (status, payload, enc),
        Err(e) => {
            eprintln!("json encode failed: {e}");
            (
                "500 Internal Server Error",
                br#"{"error":{"message":"internal server error","type":"server_error"}}"#.to_vec(),
                None,
            )
        }
    };
    let mut head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: {conn}\r\n",
        payload.len()
    );
    if let Some(e) = enc {
        let _ = write!(head, "Content-Encoding: {e}\r\n");
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes()).await?;
    stream.write_all(&payload).await?;
    stream.flush().await
}

/// Decode standard base64 (ignoring ASCII whitespace) for inline `data:image/...;base64,...` URIs.
fn decode_base64(input: &str) -> Result<Vec<u8>, &'static str> {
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

fn extract_data_uri_image(url: &str) -> Result<Vec<u8>, &'static str> {
    if let Some((_, b64)) = url.split_once(";base64,") {
        decode_base64(b64)
    } else {
        decode_base64(url)
    }
}

/// Pull inline base64 images out of a request body's `image` / `images` fields.
fn extract_inline_images(v: &serde_json::Value) -> Result<Vec<Vec<u8>>, &'static str> {
    let mut out = Vec::new();
    if let Some(s) = v.get("image") {
        let url = s
            .as_str()
            .ok_or("`image` must be a base64 data URI string")?;
        out.push(extract_data_uri_image(url)?);
    }
    if let Some(arr) = v.get("images").and_then(serde_json::Value::as_array) {
        for item in arr {
            let url = item
                .as_str()
                .ok_or("each entry in `images` must be a base64 data URI string")?;
            out.push(extract_data_uri_image(url)?);
        }
    }
    Ok(out)
}

struct ChatInput {
    formatted_prompt: String,
    image_bytes: Option<Vec<u8>>,
    stream: bool,
    max_tokens: usize,
    params: SamplingParams,
    stops: Vec<String>,
}

fn parse_chat_body(body: &[u8]) -> Result<ChatInput, &'static str> {
    let v: serde_json::Value = serde_json::from_slice(body).map_err(|_| "invalid JSON body")?;
    let msgs = v
        .get("messages")
        .and_then(serde_json::Value::as_array)
        .ok_or("missing `messages` array")?;

    let mut system_prompt = NanoEngine::DEFAULT_SYSTEM_PROMPT.to_owned();
    let mut formatted = String::new();
    let mut user_parts = Vec::new();
    let mut image_bytes: Option<Vec<u8>> = None;
    let mut saw_system = false;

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
        if role == "system" {
            system_prompt.clone_from(&content);
            saw_system = true;
            let _ = write!(formatted, "<|im_start|>system\n{content}<|im_end|>\n");
        } else {
            if !saw_system {
                saw_system = true;
                let _ = write!(formatted, "<|im_start|>system\n{system_prompt}<|im_end|>\n");
            }
            if role == "user" {
                user_parts.push(content.clone());
            }
            let _ = write!(formatted, "<|im_start|>{role}\n{content}<|im_end|>\n");
        }
    }
    if user_parts.iter().all(|p| p.trim().is_empty()) {
        return Err("prompt cannot be empty");
    }
    formatted.push_str("<|im_start|>assistant\n<think>\n");

    let mut params = SamplingParams::default();
    if let Some(tv) = v.get("temperature") {
        let t = tv
            .as_f64()
            .filter(|t| t.is_finite() && *t >= 0.0)
            .ok_or("`temperature` must be a non-negative number")?;
        params.temperature = t as f32;
        if params.temperature <= 0.0 {
            params.top_k = 1;
        }
    }
    if let Some(pv) = v.get("top_p") {
        let p = pv
            .as_f64()
            .filter(|p| p.is_finite() && *p > 0.0 && *p <= 1.0)
            .ok_or("`top_p` must be a number in (0, 1]")?;
        params.top_p = p as f32;
    }

    let max_tokens = match v
        .get("max_tokens")
        .or_else(|| v.get("max_completion_tokens"))
    {
        None => DEFAULT_CHAT_MAX_TOKENS,
        Some(val) => {
            let n = val.as_u64().or_else(|| {
                val.as_f64()
                    .filter(|f| f.is_finite() && *f >= 0.0 && f.fract() == 0.0)
                    .map(|f| f as u64)
            });
            let Some(n) = n else {
                return Err("`max_tokens` must be a non-negative integer");
            };
            (n as usize).min(MAX_COMPLETION_TOKENS)
        }
    };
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
        max_tokens,
        params,
        stops,
    })
}

fn trim_stops(text: &str, stops: &[String]) -> (String, bool) {
    stops
        .iter()
        .filter_map(|s| text.find(s.as_str()))
        .min()
        .map_or_else(
            || (text.to_owned(), false),
            |pos| (text.get(..pos).unwrap_or(text).to_owned(), true),
        )
}

fn build_chat_json(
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

fn format_sse_chunk(delta: &serde_json::Value, finish_reason: Option<&str>) -> String {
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

fn parse_dimensions(v: &serde_json::Value) -> Result<usize, &'static str> {
    match v.get("dimensions") {
        None => Ok(2048),
        Some(d) => {
            let n = d.as_u64().or_else(|| {
                d.as_f64()
                    .filter(|f| f.is_finite() && *f >= 0.0 && f.fract() == 0.0)
                    .map(|f| f as u64)
            });
            match n {
                Some(n) if (64..=2048).contains(&n) => Ok(n as usize),
                _ => Err("`dimensions` must be an integer between 64 and 2048"),
            }
        }
    }
}

async fn handle_request<S: tokio::io::AsyncWrite + Unpin>(
    stream: &mut S,
    req: &HttpRequest,
    handle: &AsyncEngineHandle,
) {
    use tokio::io::AsyncWriteExt as _;

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let body = match handle.status().await {
                Ok(st) => serde_json::json!({
                    "status": "ok",
                    "model": "yowie-2b",
                    "device": st.device,
                    "ane_enabled": st.ane_enabled,
                    "loop_depth": st.loop_depth,
                    "has_mtp": st.has_mtp,
                    "has_lt2": st.has_lt2,
                    "has_vision": st.has_vision,
                    "vision_loaded": st.vision_loaded,
                    "has_aux": st.has_aux,
                    "hot_kv_capacity": st.hot_kv_capacity,
                    "max_context_tokens": st.max_context_tokens,
                }),
                Err(e) => {
                    eprintln!("status probe failed: {e}");
                    serde_json::json!({"status": "error", "message": "internal engine error"})
                }
            };
            let _ = write_json_response(
                stream,
                "200 OK",
                &body,
                &req.accept_encoding,
                req.keep_alive,
            )
            .await;
        }
        ("GET", "/v1/models") => {
            let body = serde_json::json!({
                "object": "list",
                "data": [{
                    "id": "yowie-2b",
                    "object": "model",
                    "owned_by": "yowie",
                }],
            });
            let _ = write_json_response(
                stream,
                "200 OK",
                &body,
                &req.accept_encoding,
                req.keep_alive,
            )
            .await;
        }
        ("POST", "/v1/chat/completions") => {
            let input = match parse_chat_body(&req.body) {
                Ok(c) => c,
                Err(msg) => {
                    let _ = write_json_response(
                        stream,
                        "400 Bad Request",
                        &serde_json::json!({"error": {"message": msg, "type": "invalid_request_error"}}),
                        &req.accept_encoding,
                        req.keep_alive,
                    )
                    .await;
                    return;
                }
            };
            if input.stream {
                let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                if stream.write_all(head.as_bytes()).await.is_err() {
                    return;
                }
                let role_chunk = format_sse_chunk(
                    &serde_json::json!({"role": "assistant", "content": ""}),
                    None,
                );
                let _ = stream.write_all(role_chunk.as_bytes()).await;

                let (piece_tx, mut piece_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
                let gen_handle = handle.clone();
                let max_tok = input.max_tokens;
                let stops = input.stops.clone();
                let gen_task = tokio::spawn(async move {
                    if let Some(img) = input.image_bytes {
                        gen_handle
                            .generate_multimodal(
                                img,
                                input.formatted_prompt,
                                max_tok,
                                input.params,
                                Some(piece_tx),
                            )
                            .await
                    } else {
                        gen_handle
                            .generate_text(
                                input.formatted_prompt,
                                max_tok,
                                input.params,
                                Some(piece_tx),
                            )
                            .await
                    }
                });
                // Hold back up to (longest stop - 1) bytes so a stop sequence split
                // across two streamed chunks is still detected.
                let hold = stops
                    .iter()
                    .map(String::len)
                    .max()
                    .unwrap_or(0)
                    .saturating_sub(1);
                let mut pending = String::new();
                let mut hit_stop = false;
                while let Some(piece) = piece_rx.recv().await {
                    pending.push_str(&piece);
                    let (emit, hit) = trim_stops(&pending, &stops);
                    if hit {
                        hit_stop = true;
                        if !emit.is_empty() {
                            let chunk =
                                format_sse_chunk(&serde_json::json!({"content": emit}), None);
                            if stream.write_all(chunk.as_bytes()).await.is_err() {
                                return;
                            }
                        }
                        gen_task.abort();
                        break;
                    }
                    let mut split = pending.len().saturating_sub(hold);
                    while !pending.is_char_boundary(split) {
                        split -= 1;
                    }
                    let (send, rest) = pending.split_at(split);
                    if !send.is_empty() {
                        let chunk = format_sse_chunk(&serde_json::json!({"content": send}), None);
                        if stream.write_all(chunk.as_bytes()).await.is_err() {
                            return;
                        }
                        let _ = stream.flush().await;
                    }
                    pending = rest.to_owned();
                }
                if !hit_stop && !pending.is_empty() {
                    let chunk = format_sse_chunk(&serde_json::json!({"content": pending}), None);
                    if stream.write_all(chunk.as_bytes()).await.is_err() {
                        return;
                    }
                    let _ = stream.flush().await;
                }
                let mut length_end = false;
                let failure = if hit_stop {
                    None
                } else {
                    match gen_task.await {
                        Ok(Ok(rep)) => {
                            length_end = rep.generated_tokens >= max_tok;
                            None
                        }
                        Ok(Err(e)) => Some(e.to_string()),
                        Err(_) => Some("generation task failed".to_owned()),
                    }
                };
                if let Some(msg) = failure {
                    eprintln!("chat completion failed: {msg}");
                    let err = format!(
                        "data: {}\n\n",
                        serde_json::json!({"error": {"message": "internal engine error", "type": "server_error"}})
                    );
                    let _ = stream.write_all(err.as_bytes()).await;
                    let _ = stream.write_all(b"data: [DONE]\n\n").await;
                    let _ = stream.flush().await;
                    return;
                }
                let finish = if hit_stop {
                    "stop"
                } else if length_end {
                    "length"
                } else {
                    "stop"
                };
                let end = format_sse_chunk(&serde_json::json!({}), Some(finish));
                let _ = stream.write_all(end.as_bytes()).await;
                let _ = stream.write_all(b"data: [DONE]\n\n").await;
                let _ = stream.flush().await;
            } else {
                // Drain pieces like streaming so a stop sequence is caught
                // mid-generation; dropping `piece_rx` stops the engine,
                // which still returns its GenerationReport.
                let stops = input.stops.clone();
                let max_tok = input.max_tokens;
                let (piece_tx, mut piece_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
                let gen_handle = handle.clone();
                let gen_task = tokio::spawn(async move {
                    if let Some(img) = input.image_bytes {
                        gen_handle
                            .generate_multimodal(
                                img,
                                input.formatted_prompt,
                                max_tok,
                                input.params,
                                Some(piece_tx),
                            )
                            .await
                    } else {
                        gen_handle
                            .generate_text(
                                input.formatted_prompt,
                                max_tok,
                                input.params,
                                Some(piece_tx),
                            )
                            .await
                    }
                });
                let hold = stops
                    .iter()
                    .map(String::len)
                    .max()
                    .unwrap_or(0)
                    .saturating_sub(1);
                let mut pending = String::new();
                while let Some(piece) = piece_rx.recv().await {
                    pending.push_str(&piece);
                    let (_, hit) = trim_stops(&pending, &stops);
                    if hit {
                        break;
                    }
                    let mut split = pending.len().saturating_sub(hold);
                    while !pending.is_char_boundary(split) {
                        split -= 1;
                    }
                    pending = pending[split..].to_owned();
                }
                drop(piece_rx);
                match gen_task.await {
                    Ok(Ok(rep)) => {
                        let (content, hit_stop) = trim_stops(&rep.text, &stops);
                        let finish = if !hit_stop && rep.generated_tokens >= max_tok {
                            "length"
                        } else {
                            "stop"
                        };
                        let body = build_chat_json(&content, &rep, finish);
                        if write_json_response(
                            stream,
                            "200 OK",
                            &body,
                            &req.accept_encoding,
                            req.keep_alive,
                        )
                        .await
                        .is_err()
                        {
                            return;
                        }
                    }
                    Ok(Err(e)) => {
                        let _ = write_json_response(
                            stream,
                            "500 Internal Server Error",
                            &engine_error_body(&e),
                            &req.accept_encoding,
                            req.keep_alive,
                        )
                        .await;
                    }
                    Err(e) => {
                        eprintln!("chat completion failed: {e}");
                        let _ = write_json_response(
                            stream,
                            "500 Internal Server Error",
                            &serde_json::json!({"error": {"message": "internal engine error", "type": "server_error"}}),
                            &req.accept_encoding,
                            req.keep_alive,
                        )
                        .await;
                    }
                }
            }
        }
        ("POST", "/v1/systemone") => {
            let mut s1_req: SystemOneRequest = match serde_json::from_slice(&req.body) {
                Ok(r) => r,
                Err(e) => {
                    let _ = write_json_response(
                        stream,
                        "400 Bad Request",
                        &serde_json::json!({"error": {"message": format!("invalid systemone request: {e}")}}),
                        &req.accept_encoding,
                        req.keep_alive,
                    )
                    .await;
                    return;
                }
            };
            if let Ok(raw_v) = serde_json::from_slice::<serde_json::Value>(&req.body) {
                match extract_inline_images(&raw_v) {
                    Ok(images) => s1_req.images.extend(images),
                    Err(msg) => {
                        let _ = write_json_response(
                            stream,
                            "400 Bad Request",
                            &serde_json::json!({"error": {"message": msg, "type": "invalid_request_error"}}),
                            &req.accept_encoding,
                            req.keep_alive,
                        )
                        .await;
                        return;
                    }
                }
            }
            let (status, body) = match handle.system_one(s1_req).await {
                Ok(resp) => (
                    "200 OK",
                    serde_json::to_value(&resp).unwrap_or_else(|e| {
                        eprintln!("serialization error: {e}");
                        serde_json::json!({"error": {"message": "internal engine error", "type": "server_error"}})
                    }),
                ),
                Err(e) => (
                    "500 Internal Server Error",
                    engine_error_body(&e),
                ),
            };
            let _ =
                write_json_response(stream, status, &body, &req.accept_encoding, req.keep_alive)
                    .await;
        }
        ("POST", "/v1/embeddings") => {
            let Ok(v) = serde_json::from_slice::<serde_json::Value>(&req.body) else {
                let _ = write_json_response(
                    stream,
                    "400 Bad Request",
                    &serde_json::json!({"error": {"message": "invalid JSON body"}}),
                    &req.accept_encoding,
                    req.keep_alive,
                )
                .await;
                return;
            };
            let dim = match parse_dimensions(&v) {
                Ok(d) => d,
                Err(msg) => {
                    let _ = write_json_response(
                        stream,
                        "400 Bad Request",
                        &serde_json::json!({"error": {"message": msg, "type": "invalid_request_error"}}),
                        &req.accept_encoding,
                        req.keep_alive,
                    )
                    .await;
                    return;
                }
            };
            if let Some(input) = v.get("input")
                && !input.is_string()
            {
                let _ = write_json_response(
                    stream,
                    "400 Bad Request",
                    &serde_json::json!({"error": {"message": "`input` must be a string", "type": "invalid_request_error"}}),
                    &req.accept_encoding,
                    req.keep_alive,
                )
                .await;
                return;
            }
            let text = v
                .get("input")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_owned();
            let images = match extract_inline_images(&v) {
                Ok(imgs) => imgs,
                Err(msg) => {
                    let _ = write_json_response(
                        stream,
                        "400 Bad Request",
                        &serde_json::json!({"error": {"message": msg, "type": "invalid_request_error"}}),
                        &req.accept_encoding,
                        req.keep_alive,
                    )
                    .await;
                    return;
                }
            };
            let (status, body) = match handle.embed(text, images, dim).await {
                Ok(emb) => (
                    "200 OK",
                    serde_json::json!({
                        "object": "list",
                        "model": "yowie-2b",
                        "data": [{
                            "object": "embedding",
                            "index": 0,
                            "embedding": emb,
                        }],
                    }),
                ),
                Err(e) => ("500 Internal Server Error", engine_error_body(&e)),
            };
            let _ =
                write_json_response(stream, status, &body, &req.accept_encoding, req.keep_alive)
                    .await;
        }
        _ => {
            let _ = write_json_response(
                stream,
                "404 Not Found",
                &serde_json::json!({
                    "error": {
                        "message": "unknown route; use GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/systemone, or POST /v1/embeddings",
                        "type": "invalid_request_error",
                    }
                }),
                &req.accept_encoding,
                req.keep_alive,
            )
            .await;
        }
    }
}

fn is_loopback_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    let bare = host
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(host);
    bare.parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

/// Start the OpenAI-compatible HTTP server for `Yowie-2B`.
pub async fn run_serve(args: &[String]) -> nano_engine::Result<()> {
    const READ_REQUEST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

    let mut model_path = PathBuf::from(DEFAULT_MODEL_PATH);
    let mut host = "127.0.0.1".to_owned();
    let mut port = 8080_u16;

    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--model" => {
                model_path = PathBuf::from(super::cli::flag_value(args, &mut idx, "--model")?)
            }
            "--host" => host = super::cli::flag_value(args, &mut idx, "--host")?.to_owned(),
            "--port" => port = super::cli::flag_value_parse(args, &mut idx, "--port")?,
            other => {
                return Err(nano_engine::Error::InvalidArgument(format!(
                    "unknown serve option {other:?}"
                )));
            }
        }
    }

    if !is_loopback_host(&host) {
        return Err(nano_engine::Error::InvalidArgument(format!(
            "--host {host:?} is not loopback: this server is loopback-only \
             (it only permits loopback Host headers), so a non-loopback bind \
             can never serve ordinary requests"
        )));
    }

    let listener = tokio::net::TcpListener::bind((host.as_str(), port)).await?;
    let bound_port = listener.local_addr()?.port();

    let handle = AsyncEngineHandle::open(&model_path).await?;

    let banner = Style::new().cyan().bold().for_stderr();
    eprintln!(
        "{}",
        banner.apply_to(format!(
            "Yowie-2B server listening on http://{host}:{bound_port} (zstd-dict enabled, {})",
            handle.device_name()
        ))
    );

    loop {
        let (socket, _) = match listener.accept().await {
            Ok(conn) => conn,
            Err(e) => {
                eprintln!("accept error (continuing): {e}");
                continue;
            }
        };
        let h = handle.clone();
        tokio::spawn(async move {
            let (rd, mut wr) = socket.into_split();
            // One buffered reader per connection: pipelined keep-alive requests
            // must not lose bytes prefetched here.
            let mut reader = tokio::io::BufReader::new(rd);
            loop {
                let mut req = match tokio::time::timeout(
                    READ_REQUEST_TIMEOUT,
                    read_http_request(&mut reader),
                )
                .await
                {
                    Ok(Ok(Some(req))) => req,
                    Ok(Ok(None)) => break, // clean EOF
                    Ok(Err(ReadHttpError::Io(e))) => {
                        eprintln!("connection error (closing): {e}");
                        break;
                    }
                    Ok(Err(ReadHttpError::Rejected(rej))) => {
                        let body = serde_json::json!({"error": {"message": rej.message, "type": "invalid_request_error"}});
                        let _ = write_json_response(&mut wr, rej.status, &body, "", false).await;
                        break;
                    }
                    Err(_) => {
                        let body = serde_json::json!({"error": {"message": "request read timed out", "type": "invalid_request_error"}});
                        let _ =
                            write_json_response(&mut wr, "408 Request Timeout", &body, "", false)
                                .await;
                        break;
                    }
                };
                // Streaming chat completions close after the response; everything
                // else honors keep-alive. One computed value drives both the
                // response header and the loop.
                let is_streaming_chat = req.method == "POST"
                    && req.path == "/v1/chat/completions"
                    && serde_json::from_slice::<serde_json::Value>(&req.body)
                        .ok()
                        .and_then(|v| v.get("stream").and_then(serde_json::Value::as_bool))
                        .unwrap_or(false);
                let keep_alive = req.keep_alive && !is_streaming_chat;
                req.keep_alive = keep_alive;
                handle_request(&mut wr, &req, &h).await;
                if !keep_alive {
                    break;
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_and_chat_body_parsing() {
        let decoded = decode_base64("SGVsbG8gWW93aWUh").unwrap();
        assert_eq!(decoded, b"Hello Yowie!");

        let body = serde_json::json!({
            "model": "yowie-2b",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this document?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,SGVsbG8="}}
                ]
            }],
            "temperature": 0.2,
            "max_tokens": 64,
            "stop": "END"
        });
        let parsed = parse_chat_body(&serde_json::to_vec(&body).unwrap()).unwrap();
        assert!(parsed.formatted_prompt.contains("What is this document?"));
        assert_eq!(parsed.image_bytes.as_deref(), Some(b"Hello".as_slice()));
        assert_eq!(parsed.max_tokens, 64);
        assert_eq!(parsed.stops, vec!["END".to_owned()]);
    }

    #[test]
    fn zstd_dict_response_roundtrip() {
        let v = serde_json::json!({"status": "ok", "model": "yowie-2b"});
        let (bytes, enc) = encode_json_payload(&v, "gzip, zstd-dict").unwrap();
        assert_eq!(enc, Some("zstd-dict"));
        let decoded = decode_request_body(bytes, "zstd-dict").unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&decoded).unwrap(),
            v
        );
    }

    #[test]
    fn accept_encoding_q_zero_not_selected() {
        let v = serde_json::json!({"status": "ok"});
        assert_eq!(encode_json_payload(&v, "zstd;q=0").unwrap().1, None);
        assert_eq!(encode_json_payload(&v, "zstd-dict;q=0").unwrap().1, None);
        assert_eq!(
            encode_json_payload(&v, "zstd-dict;q=0, zstd").unwrap().1,
            Some("zstd")
        );
        assert_eq!(
            encode_json_payload(&v, "zstd ; q=0, zstd-dict").unwrap().1,
            Some("zstd-dict")
        );
    }

    fn parse_with(extra: serde_json::Value) -> Result<ChatInput, &'static str> {
        let mut body = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}]
        });
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        parse_chat_body(&serde_json::to_vec(&body).unwrap())
    }

    #[test]
    fn chat_body_validation() {
        for bad in [
            serde_json::json!({"max_tokens": -1}),
            serde_json::json!({"max_tokens": 1.5}),
            serde_json::json!({"max_tokens": "64"}),
            serde_json::json!({"max_tokens": true}),
            serde_json::json!({"max_tokens": null}),
            serde_json::json!({"max_completion_tokens": -2}),
        ] {
            assert_eq!(
                parse_with(bad).err(),
                Some("`max_tokens` must be a non-negative integer")
            );
        }
        assert_eq!(
            parse_with(serde_json::json!({"max_tokens": 64.0}))
                .unwrap()
                .max_tokens,
            64
        );
        assert_eq!(
            parse_with(serde_json::json!({"max_tokens": 999_999}))
                .unwrap()
                .max_tokens,
            MAX_COMPLETION_TOKENS
        );
        assert_eq!(
            parse_with(serde_json::json!({"temperature": -0.1})).err(),
            Some("`temperature` must be a non-negative number")
        );
        assert_eq!(
            parse_with(serde_json::json!({"temperature": "hot"})).err(),
            Some("`temperature` must be a non-negative number")
        );
        assert!(parse_with(serde_json::json!({"temperature": 0})).is_ok());
        assert_eq!(
            parse_with(serde_json::json!({"top_p": 1.5})).err(),
            Some("`top_p` must be a number in (0, 1]")
        );
        assert_eq!(
            parse_with(serde_json::json!({"top_p": 0})).err(),
            Some("`top_p` must be a number in (0, 1]")
        );
        assert!(parse_with(serde_json::json!({"top_p": 1.0})).is_ok());
    }

    #[test]
    fn dimensions_validation() {
        let err = Some("`dimensions` must be an integer between 64 and 2048");
        assert_eq!(parse_dimensions(&serde_json::json!({})), Ok(2048));
        assert_eq!(
            parse_dimensions(&serde_json::json!({"dimensions": 64})),
            Ok(64)
        );
        assert_eq!(
            parse_dimensions(&serde_json::json!({"dimensions": 2048})),
            Ok(2048)
        );
        assert_eq!(
            parse_dimensions(&serde_json::json!({"dimensions": 100.0})),
            Ok(100)
        );
        for bad in [
            serde_json::json!({"dimensions": 63}),
            serde_json::json!({"dimensions": 2049}),
            serde_json::json!({"dimensions": -1}),
            serde_json::json!({"dimensions": 100.5}),
            serde_json::json!({"dimensions": "1024"}),
        ] {
            assert_eq!(parse_dimensions(&bad).err(), err);
        }
    }

    #[test]
    fn loopback_host_check() {
        for ok in ["127.0.0.1", "::1", "[::1]", "localhost", "LOCALHOST"] {
            assert!(is_loopback_host(ok), "{ok}");
        }
        for bad in ["0.0.0.0", "::", "192.168.1.1", "example.com"] {
            assert!(!is_loopback_host(bad), "{bad}");
        }
    }
}
