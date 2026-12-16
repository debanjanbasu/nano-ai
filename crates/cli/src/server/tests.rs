use super::body::*;
use super::http::*;
use super::stream::*;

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
    // `max_tokens` / `max_completion_tokens`: a valid positive integer
    // caps generation; absent or malformed values are uncapped
    // (`usize::MAX`, engine-bounded at the context window), not errors.
    for fallback in [
        serde_json::json!({"max_tokens": -1}),
        serde_json::json!({"max_tokens": 1.5}),
        serde_json::json!({"max_tokens": "64"}),
        serde_json::json!({"max_tokens": true}),
        serde_json::json!({"max_tokens": null}),
        serde_json::json!({"max_completion_tokens": -2}),
        serde_json::json!({}),
    ] {
        assert_eq!(
            parse_with(fallback).unwrap().params.max_new_tokens,
            usize::MAX
        );
    }
    assert_eq!(
        parse_with(serde_json::json!({"max_tokens": 123}))
            .unwrap()
            .params
            .max_new_tokens,
        123
    );
    assert_eq!(
        parse_with(serde_json::json!({"max_tokens": 7, "max_completion_tokens": 9}))
            .unwrap()
            .params
            .max_new_tokens,
        9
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
