use std::fmt::Write as _;

pub(super) const MAX_HTTP_HEADER_LINE_BYTES: usize = 8 * 1024;
pub(super) const MAX_HTTP_HEADERS: usize = 64;
pub(super) const MAX_HTTP_BODY_BYTES: usize = 32 * 1024 * 1024;

pub(super) struct HttpRequest {
    pub(super) method: String,
    pub(super) path: String,
    pub(super) accept_encoding: String,
    pub(super) keep_alive: bool,
    pub(super) body: Vec<u8>,
}

pub(super) fn decode_request_body(
    body: Vec<u8>,
    content_encoding: &str,
) -> std::io::Result<Vec<u8>> {
    let enc = content_encoding.trim();
    if enc.is_empty() || enc.eq_ignore_ascii_case("identity") {
        return Ok(body);
    }
    let dict = if enc.eq_ignore_ascii_case("zstd-dict") {
        yowie_engine::artifact::http_zstd_dict()
    } else if enc.eq_ignore_ascii_case("zstd") {
        &[]
    } else {
        return Ok(body);
    };
    yowie_engine::artifact::zstd_decompress_with_dict(&body, dict, MAX_HTTP_BODY_BYTES)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))
}

pub(super) fn encoding_acceptable(accept_encoding: &str, target: &str) -> bool {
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

pub(super) fn encode_json_payload(
    body: &serde_json::Value,
    accept_encoding: &str,
) -> Result<(Vec<u8>, Option<&'static str>), serde_json::Error> {
    let payload = serde_json::to_vec(body)?;
    if encoding_acceptable(accept_encoding, "zstd-dict")
        && let Ok(compressed) = yowie_engine::artifact::zstd_compress_with_dict(
            &payload,
            yowie_engine::artifact::http_zstd_dict(),
            3,
        )
    {
        return Ok((compressed, Some("zstd-dict")));
    }
    if encoding_acceptable(accept_encoding, "zstd")
        && let Ok(compressed) = yowie_engine::artifact::zstd_compress_with_dict(&payload, &[], 3)
    {
        return Ok((compressed, Some("zstd")));
    }
    Ok((payload, None))
}

pub(super) async fn read_bounded_line<R: tokio::io::AsyncBufRead + Unpin>(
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
pub(super) struct Rejected {
    pub(super) status: &'static str,
    pub(super) message: String,
}

pub(super) enum ReadHttpError {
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
pub(super) fn engine_error_body(e: &yowie_engine::Error) -> (&'static str, serde_json::Value) {
    if let yowie_engine::Error::InvalidArgument(msg) = e {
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

pub(super) fn reject(status: &'static str, message: impl Into<String>) -> ReadHttpError {
    ReadHttpError::Rejected(Rejected {
        status,
        message: message.into(),
    })
}

/// Host header check against DNS rebinding: only loopback names/addresses
pub(super) fn is_allowed_host(host: &str) -> bool {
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
pub(super) fn is_allowed_origin(origin: &str) -> bool {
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
pub(super) fn validate_host_origin(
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
pub(super) async fn read_http_request<R: tokio::io::AsyncBufRead + Unpin>(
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

pub(super) async fn write_json_response<W: tokio::io::AsyncWrite + Unpin>(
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

pub(super) fn is_loopback_host(host: &str) -> bool {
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
