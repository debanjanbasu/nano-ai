//! OpenAI-compatible HTTP/1.1 inference server for **`Yowie-2B`**:
//! - `GET  /health`
//! - `GET  /v1/models`
//! - `POST /v1/chat/completions` (streaming SSE & non-streaming JSON, text + base64 images)
//! - `POST /v1/systemone` (`TypeSafe` Choice/Noul/Score decisions with lazy System One `LoRA`)
//! - `POST /v1/embeddings` (Matryoshka `64..=2048d` multimodal embeddings)

use std::fmt::Write as _;
use std::path::PathBuf;

use console::Style;
use nano_engine::model::{AsyncEngineHandle, GenerationReport, MAX_CONTEXT_TOKENS, NanoEngine};
use nano_engine::sampler::SamplingParams;
use nano_engine::system_one::SystemOneRequest;

use super::DEFAULT_MODEL_PATH;

const MAX_HTTP_HEADER_LINE_BYTES: usize = 8 * 1024;
const MAX_HTTP_HEADERS: usize = 64;
const MAX_HTTP_BODY_BYTES: usize = 32 * 1024 * 1024;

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

/// Map an engine error to an HTTP response: `InvalidArgument` is the client's
/// fault (400 with its message); anything else is a 500 whose details stay in
/// the server log.
fn engine_error_body(e: &nano_engine::Error) -> (&'static str, serde_json::Value) {
    if let nano_engine::Error::InvalidArgument(msg) = e {
        return (
            "400 Bad Request",
            serde_json::json!({"error": {"message": msg.clone(), "type": "invalid_request_error"}}),
        );
    }
    eprintln!("engine error: {e}");
    (
        "500 Internal Server Error",
        serde_json::json!({"error": {"message": "internal engine error", "type": "server_error"}}),
    )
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
    name == "127.0.0.1" || name == "::1" || name.eq_ignore_ascii_case("localhost")
}

/// An `Origin` header is allowed only when its authority is loopback, like
/// `Host`: a browser page from any other origin must not reach this server.
fn is_allowed_origin(origin: &str) -> bool {
    let origin = origin.trim();
    let authority = match origin.split_once("://") {
        Some((_, rest)) => rest,
        None => origin,
    };
    let authority = authority.split('/').next().unwrap_or_default();
    !authority.is_empty() && is_allowed_host(authority)
}

/// HTTP/1.1 requires a `Host` header; whenever present, `Host` (and `Origin`,
/// when sent) must be loopback.
fn validate_host_origin(
    version: &str,
    host: Option<&str>,
    origin: Option<&str>,
) -> Result<(), ReadHttpError> {
    if version.eq_ignore_ascii_case("HTTP/1.1") && host.is_none() {
        return Err(reject("400 Bad Request", "missing Host header"));
    }
    if let Some(host) = host
        && !is_allowed_host(host)
    {
        return Err(reject("403 Forbidden", "forbidden Host header"));
    }
    if let Some(origin) = origin
        && !is_allowed_origin(origin)
    {
        return Err(reject("403 Forbidden", "forbidden Origin header"));
    }
    Ok(())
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
    let version = parts.next().unwrap_or_default().to_owned();
    let mut content_length: Option<usize> = None;
    let mut transfer_encoding = String::new();
    let mut accept_encoding = String::new();
    let mut content_encoding = String::new();
    let mut connection = String::new();
    let mut host_header: Option<String> = None;
    let mut origin_header: Option<String> = None;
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
            } else if k.eq_ignore_ascii_case("origin") {
                origin_header = Some(v.to_owned());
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
    validate_host_origin(&version, host_header.as_deref(), origin_header.as_deref())?;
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

/// Pull inline base64 image URLs out of a request body's `image` / `images` fields.
fn inline_image_urls(v: &serde_json::Value) -> Result<Vec<String>, &'static str> {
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
fn extract_inline_images(v: &serde_json::Value) -> Result<Vec<Vec<u8>>, &'static str> {
    inline_image_urls(v)?
        .iter()
        .map(|u| extract_data_uri_image(u))
        .collect()
}

/// Async twin of `extract_inline_images`: the base64 decode runs on the blocking
/// pool so a large inline image never stalls the async runtime's workers.
async fn decode_inline_images_async(v: &serde_json::Value) -> Result<Vec<Vec<u8>>, &'static str> {
    let urls = inline_image_urls(v)?;
    tokio::task::spawn_blocking(move || urls.iter().map(|u| extract_data_uri_image(u)).collect())
        .await
        .unwrap_or(Err("image decode task failed"))
}

fn nonneg_int(v: &serde_json::Value) -> Option<u64> {
    v.as_u64().or_else(|| {
        v.as_f64()
            .filter(|f| f.is_finite() && *f >= 0.0 && f.fract() == 0.0)
            .map(|f| f as u64)
    })
}

struct ChatInput {
    formatted_prompt: String,
    image_bytes: Option<Vec<u8>>,
    stream: bool,
    params: SamplingParams,
    stops: Vec<String>,
}

fn parse_chat_body(body: &[u8]) -> Result<ChatInput, &'static str> {
    let v: serde_json::Value = serde_json::from_slice(body).map_err(|_| "invalid JSON body")?;
    let msgs = v
        .get("messages")
        .and_then(serde_json::Value::as_array)
        .ok_or("missing `messages` array")?;

    let mut messages: Vec<(String, String)> = Vec::new();
    let mut user_parts = Vec::new();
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
        if role == "user" {
            user_parts.push(content.clone());
        }
        messages.push((role.to_owned(), content));
    }
    if image_bytes.is_none() && user_parts.iter().all(|p| p.trim().is_empty()) {
        return Err("prompt cannot be empty");
    }
    let formatted = NanoEngine::format_chat_messages(&messages, None);

    // `max_tokens` / `max_completion_tokens` are accepted and ignored:
    // generation runs until EOS, a stop sequence, cancellation, or the
    // context window is full. There is no client-set token budget.
    let mut params = SamplingParams::default();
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

fn find_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops.iter().filter_map(|s| text.find(s.as_str())).min()
}

enum Drain {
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
struct StopScanner {
    stops: Vec<String>,
    hold: usize,
    pending: String,
}

impl StopScanner {
    fn new(stops: Vec<String>) -> Self {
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
    fn feed(&mut self, piece: &str) -> (String, bool) {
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
    fn finish(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

fn trim_stops(text: &str, stops: &[String]) -> (String, bool) {
    find_stop(text, stops).map_or_else(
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
fn parse_embedding_input(v: &serde_json::Value) -> Result<String, &'static str> {
    match v.get("input") {
        Some(serde_json::Value::String(s)) => Ok(s.clone()),
        Some(_) => Err("`input` must be a string"),
        None => Err("`input` is required"),
    }
}

/// Handle one request; returns whether the connection may stay open
/// afterwards (streaming chat responses always close it).
async fn handle_request<S: tokio::io::AsyncWrite + Unpin, R: tokio::io::AsyncBufRead + Unpin>(
    stream: &mut S,
    reader: &mut R,
    req: &HttpRequest,
    handle: &AsyncEngineHandle,
) -> bool {
    use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _};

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
            let req_body = req.body.clone();
            let parsed = tokio::task::spawn_blocking(move || parse_chat_body(&req_body))
                .await
                .unwrap_or(Err("request parse task failed"));
            let input = match parsed {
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
                    return req.keep_alive;
                }
            };
            if input.stream {
                let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                if stream.write_all(head.as_bytes()).await.is_err() {
                    return false;
                }
                let role_chunk = format_sse_chunk(
                    &serde_json::json!({"role": "assistant", "content": ""}),
                    None,
                );
                let _ = stream.write_all(role_chunk.as_bytes()).await;

                let (piece_tx, mut piece_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
                let gen_handle = handle.clone();
                let stops = input.stops.clone();
                let gen_task = tokio::spawn(async move {
                    if let Some(img) = input.image_bytes {
                        gen_handle
                            .generate_multimodal(
                                img,
                                input.formatted_prompt,
                                input.params,
                                Some(piece_tx),
                            )
                            .await
                    } else {
                        gen_handle
                            .generate_text(input.formatted_prompt, input.params, Some(piece_tx))
                            .await
                    }
                });
                let mut scanner = StopScanner::new(stops);
                let mut hit_stop = false;
                while let Some(piece) = piece_rx.recv().await {
                    let (emit, hit) = scanner.feed(&piece);
                    if !emit.is_empty() {
                        let chunk = format_sse_chunk(&serde_json::json!({"content": emit}), None);
                        if stream.write_all(chunk.as_bytes()).await.is_err() {
                            gen_task.abort();
                            return false;
                        }
                        let _ = stream.flush().await;
                    }
                    if hit {
                        hit_stop = true;
                        gen_task.abort();
                        break;
                    }
                }
                if !hit_stop {
                    let tail = scanner.finish();
                    if !tail.is_empty() {
                        let chunk = format_sse_chunk(&serde_json::json!({"content": tail}), None);
                        if stream.write_all(chunk.as_bytes()).await.is_err() {
                            gen_task.abort();
                            return false;
                        }
                        let _ = stream.flush().await;
                    }
                }
                let mut length_end = false;
                let failure = if hit_stop {
                    None
                } else {
                    match gen_task.await {
                        Ok(Ok(rep)) => {
                            length_end =
                                rep.prompt_tokens + rep.generated_tokens >= MAX_CONTEXT_TOKENS;
                            None
                        }
                        Ok(Err(e)) => Some(engine_error_body(&e).1),
                        Err(e) => {
                            eprintln!("chat completion failed: {e}");
                            Some(
                                serde_json::json!({"error": {"message": "internal engine error", "type": "server_error"}}),
                            )
                        }
                    }
                };
                if let Some(body) = failure {
                    let err = format!("data: {body}\n\n");
                    let _ = stream.write_all(err.as_bytes()).await;
                    let _ = stream.write_all(b"data: [DONE]\n\n").await;
                    let _ = stream.flush().await;
                    return false;
                }
                let finish = if length_end && !hit_stop {
                    "length"
                } else {
                    "stop"
                };
                let end = format_sse_chunk(&serde_json::json!({}), Some(finish));
                let _ = stream.write_all(end.as_bytes()).await;
                let _ = stream.write_all(b"data: [DONE]\n\n").await;
                let _ = stream.flush().await;
                return false;
            }
            // Drain pieces like streaming so a stop sequence is caught
            // mid-generation; dropping `piece_rx` stops the engine,
            // which still returns its GenerationReport. While draining,
            // also watch the read side: if the client disconnects
            // (EOF), abort generation instead of burning it to the end.
            let stops = input.stops.clone();
            let (piece_tx, mut piece_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
            let gen_handle = handle.clone();
            let gen_task = tokio::spawn(async move {
                if let Some(img) = input.image_bytes {
                    gen_handle
                        .generate_multimodal(
                            img,
                            input.formatted_prompt,
                            input.params,
                            Some(piece_tx),
                        )
                        .await
                } else {
                    gen_handle
                        .generate_text(input.formatted_prompt, input.params, Some(piece_tx))
                        .await
                }
            });
            let mut scanner = StopScanner::new(stops.clone());
            let mut probe = true;
            let mut disconnected = false;
            loop {
                let drain = if probe {
                    tokio::select! {
                        biased;
                        piece = piece_rx.recv() => piece.map_or(Drain::Closed, Drain::Piece),
                        res = reader.fill_buf() => res.map_or(Drain::Gone, |buf| {
                            if buf.is_empty() {
                                Drain::Gone
                            } else {
                                Drain::Data
                            }
                        }),
                    }
                } else {
                    piece_rx.recv().await.map_or(Drain::Closed, Drain::Piece)
                };
                match drain {
                    Drain::Piece(piece) => {
                        let (_, hit) = scanner.feed(&piece);
                        if hit {
                            break;
                        }
                    }
                    Drain::Data => probe = false,
                    Drain::Closed => break,
                    Drain::Gone => {
                        disconnected = true;
                        break;
                    }
                }
            }
            if disconnected {
                gen_task.abort();
                return false;
            }
            drop(piece_rx);
            match gen_task.await {
                Ok(Ok(rep)) => {
                    let (content, hit_stop) = trim_stops(&rep.text, &stops);
                    let finish = if !hit_stop
                        && rep.prompt_tokens + rep.generated_tokens >= MAX_CONTEXT_TOKENS
                    {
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
                        return false;
                    }
                }
                Ok(Err(e)) => {
                    let (status, body) = engine_error_body(&e);
                    let _ = write_json_response(
                        stream,
                        status,
                        &body,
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
                    return req.keep_alive;
                }
            };
            if let Ok(raw_v) = serde_json::from_slice::<serde_json::Value>(&req.body) {
                match decode_inline_images_async(&raw_v).await {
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
                        return req.keep_alive;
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
                Err(e) => engine_error_body(&e),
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
                return req.keep_alive;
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
                    return req.keep_alive;
                }
            };
            let text = match parse_embedding_input(&v) {
                Ok(t) => t,
                Err(msg) => {
                    let _ = write_json_response(
                        stream,
                        "400 Bad Request",
                        &serde_json::json!({"error": {"message": msg, "type": "invalid_request_error"}}),
                        &req.accept_encoding,
                        req.keep_alive,
                    )
                    .await;
                    return req.keep_alive;
                }
            };
            let images = match decode_inline_images_async(&v).await {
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
                    return req.keep_alive;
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
                Err(e) => engine_error_body(&e),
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
    req.keep_alive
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
                model_path = PathBuf::from(super::cli::flag_value(args, &mut idx, "--model")?);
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
                let req = match tokio::time::timeout(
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
                // The handler decides whether the connection stays open
                // (it parses `stream` from the chat body itself; no
                // second pre-parse of the body here).
                let keep_alive = handle_request(&mut wr, &mut reader, &req, &h).await;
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
        let serde_json::Value::Object(extra) = extra else {
            unreachable!("test helper expects a JSON object")
        };
        body.as_object_mut().unwrap().extend(extra);
        parse_chat_body(&serde_json::to_vec(&body).unwrap())
    }

    #[test]
    fn chat_body_validation() {
        // `max_tokens` / `max_completion_tokens` are accepted and ignored,
        // whatever their value or shape.
        for ignored in [
            serde_json::json!({"max_tokens": -1}),
            serde_json::json!({"max_tokens": 1.5}),
            serde_json::json!({"max_tokens": "64"}),
            serde_json::json!({"max_tokens": true}),
            serde_json::json!({"max_tokens": null}),
            serde_json::json!({"max_tokens": 999_999}),
            serde_json::json!({"max_completion_tokens": -2}),
        ] {
            assert!(parse_with(ignored).is_ok());
        }
        assert_eq!(
            parse_with(serde_json::json!({"temperature": -0.1})).err(),
            Some("`temperature` must be a non-negative number")
        );
        assert_eq!(
            parse_with(serde_json::json!({"temperature": "hot"})).err(),
            Some("`temperature` must be a non-negative number")
        );
        assert!(parse_with(serde_json::json!({"temperature": 0})).is_ok());
        // No upper cap on temperature, but a value that overflows f32 on
        // cast is rejected.
        assert_eq!(
            parse_with(serde_json::json!({"temperature": 5.0}))
                .unwrap()
                .params
                .temperature,
            5.0
        );
        assert_eq!(
            parse_with(serde_json::json!({"temperature": 1e300})).err(),
            Some("`temperature` must be a non-negative number")
        );
        assert_eq!(
            parse_with(serde_json::json!({"top_p": 1.5})).err(),
            Some("`top_p` must be a number in (0, 1]")
        );
        assert_eq!(
            parse_with(serde_json::json!({"top_p": 0})).err(),
            Some("`top_p` must be a number in (0, 1]")
        );
        assert!(parse_with(serde_json::json!({"top_p": 1.0})).is_ok());
        let params = parse_with(serde_json::json!({
            "top_k": 40,
            "min_p": 0.05,
            "repetition_penalty": 1.2,
            "seed": 7
        }))
        .unwrap()
        .params;
        assert_eq!(params.top_k, 40);
        assert_eq!(params.min_p, 0.05);
        assert_eq!(params.repetition_penalty, 1.2);
        assert_eq!(params.seed, 7);
        assert_eq!(
            parse_with(serde_json::json!({"top_k": -1})).err(),
            Some("`top_k` must be a non-negative integer")
        );
        assert_eq!(
            parse_with(serde_json::json!({"top_k": 1.5})).err(),
            Some("`top_k` must be a non-negative integer")
        );
        assert_eq!(
            parse_with(serde_json::json!({"min_p": 1.5})).err(),
            Some("`min_p` must be a number in [0, 1]")
        );
        assert_eq!(
            parse_with(serde_json::json!({"repetition_penalty": 0})).err(),
            Some("`repetition_penalty` must be a positive number")
        );
        assert_eq!(
            parse_with(serde_json::json!({"seed": -1})).err(),
            Some("`seed` must be a non-negative integer")
        );
        // temperature 0 is greedy regardless of an explicit top_k.
        assert_eq!(
            parse_with(serde_json::json!({"temperature": 0, "top_k": 40}))
                .unwrap()
                .params
                .top_k,
            1
        );
    }

    #[test]
    fn image_only_chat_parses() {
        let body = serde_json::json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,SGVsbG8="}}
                ]
            }]
        });
        let parsed = parse_chat_body(&serde_json::to_vec(&body).unwrap()).unwrap();
        assert_eq!(parsed.image_bytes.as_deref(), Some(b"Hello".as_slice()));
    }

    #[test]
    fn embedding_input_required() {
        assert_eq!(
            parse_embedding_input(&serde_json::json!({})).err(),
            Some("`input` is required")
        );
        assert_eq!(
            parse_embedding_input(&serde_json::json!({"input": 42})).err(),
            Some("`input` must be a string")
        );
        assert_eq!(
            parse_embedding_input(&serde_json::json!({"input": "hi"})).unwrap(),
            "hi"
        );
    }

    #[test]
    fn images_non_array_rejected() {
        assert_eq!(
            extract_inline_images(&serde_json::json!({"images": "data:image/png;base64,SGVsbG8="}))
                .err(),
            Some("`images` must be an array")
        );
        assert_eq!(
            extract_inline_images(&serde_json::json!({"images": 42})).err(),
            Some("`images` must be an array")
        );
        assert_eq!(
            extract_inline_images(&serde_json::json!({"images": [42]})).err(),
            Some("each entry in `images` must be a base64 data URI string")
        );
        assert_eq!(
            extract_inline_images(&serde_json::json!({"images": []})).unwrap(),
            Vec::<Vec<u8>>::new()
        );
        assert_eq!(
            extract_inline_images(&serde_json::json!({"image": 42})).err(),
            Some("`image` must be a base64 data URI string")
        );
    }

    #[test]
    fn host_origin_validation() {
        assert!(is_allowed_origin("http://127.0.0.1:8080"));
        assert!(is_allowed_origin("http://localhost"));
        assert!(is_allowed_host("LOCALHOST:8080"));
        assert!(!is_allowed_origin("https://example.com"));
        assert!(!is_allowed_origin("http://192.168.1.1:8080"));
        assert!(!is_allowed_origin("null"));
        assert!(
            validate_host_origin(
                "HTTP/1.1",
                Some("127.0.0.1:8080"),
                Some("http://localhost:8080")
            )
            .is_ok()
        );
        assert!(validate_host_origin("HTTP/1.0", None, None).is_ok());
        assert!(matches!(
            validate_host_origin("HTTP/1.1", None, None),
            Err(ReadHttpError::Rejected(r)) if r.status == "400 Bad Request"
        ));
        assert!(matches!(
            validate_host_origin("HTTP/1.1", Some("example.com"), None),
            Err(ReadHttpError::Rejected(r)) if r.status == "403 Forbidden"
        ));
        assert!(matches!(
            validate_host_origin("HTTP/1.1", Some("127.0.0.1"), Some("https://example.com")),
            Err(ReadHttpError::Rejected(r)) if r.status == "403 Forbidden"
        ));
    }

    #[test]
    fn stop_scanner_incremental() {
        // Stop split across pieces, with text after it in the last piece.
        let mut scanner = StopScanner::new(vec!["END".to_owned()]);
        let mut out = String::new();
        let (emit, hit) = scanner.feed("hello E");
        assert!(!hit);
        out.push_str(&emit);
        let (emit, hit) = scanner.feed("ND world");
        assert!(hit);
        out.push_str(&emit);
        assert_eq!(out, "hello ");
        // No stop: held-back tail flushes via finish().
        let mut scanner = StopScanner::new(vec!["END".to_owned()]);
        let mut out = scanner.feed("hello").0;
        out.push_str(&scanner.finish());
        assert_eq!(out, "hello");
        // No stops: everything emits immediately.
        let mut scanner = StopScanner::new(Vec::new());
        assert_eq!(scanner.feed("abc"), ("abc".to_owned(), false));
        assert_eq!(scanner.finish(), "");
        // Multi-byte text survives holdback on char boundaries.
        let mut scanner = StopScanner::new(vec!["END".to_owned()]);
        let mut out = String::new();
        for piece in ["héllo ", "wörld"] {
            out.push_str(&scanner.feed(piece).0);
        }
        out.push_str(&scanner.finish());
        assert_eq!(out, "héllo wörld");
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
