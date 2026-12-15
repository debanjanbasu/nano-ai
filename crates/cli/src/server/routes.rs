use super::body::{
    decode_inline_images_async, parse_chat_body, parse_dimensions, parse_embedding_input,
};
use super::http::{HttpRequest, engine_error_body, write_json_response};
use super::stream::{Drain, StopScanner, build_chat_json, format_sse_chunk, trim_stops};
use nano_engine::model::{AsyncEngineHandle, MAX_CONTEXT_TOKENS};
use nano_engine::system_one::SystemOneRequest;

/// Handle one request; returns whether the connection may stay open
/// afterwards (streaming chat responses always close it).
pub(super) async fn handle_request<
    S: tokio::io::AsyncWrite + Unpin,
    R: tokio::io::AsyncBufRead + Unpin,
>(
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
                let max_new_tokens = input.params.max_new_tokens;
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
                            length_end = rep.generated_tokens >= max_new_tokens
                                || rep.prompt_tokens + rep.generated_tokens >= MAX_CONTEXT_TOKENS;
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
            let max_new_tokens = input.params.max_new_tokens;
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
                        && (rep.generated_tokens >= max_new_tokens
                            || rep.prompt_tokens + rep.generated_tokens >= MAX_CONTEXT_TOKENS)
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
