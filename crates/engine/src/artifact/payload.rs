use std::io::{Read as _, Write as _};
use std::sync::{LazyLock, Mutex, PoisonError};

use crate::Error;

use super::codec::{
    byte_shuffle4_decode, byte_shuffle4_decode_serial, byte_shuffle4_encode,
    col_delta_post_decode_in_place, col_delta_pre_encode_in_place, par_each, par_for,
};
use super::{ArtifactHeader, ZSTD_FRAME_BYTES};

/// Decompress one zstd frame of `out.len()` bytes into `out`, un-shuffling byte planes when
/// `shuffled` (`parallel` lets a lone payload-sized legacy frame use every core).
fn decode_frame(
    src: &[u8],
    out: &mut [u8],
    dict: &[u8],
    shuffled: bool,
    parallel: bool,
) -> crate::Result<()> {
    let mut decoder = zstd::bulk::Decompressor::with_dictionary(dict)?;
    // Legacy single-frame artifacts use a 2^28 window (above zstd's default limit).
    decoder.window_log_max(31)?;
    let written = if shuffled {
        let mut planes = Vec::with_capacity(out.len());
        let written = decoder.decompress_to_buffer(src, &mut planes)?;
        if written == out.len() {
            if parallel {
                byte_shuffle4_decode(&planes, out);
            } else {
                byte_shuffle4_decode_serial(&planes, out);
            }
        }
        written
    } else {
        decoder.decompress_to_buffer(src, out)?
    };
    if written != out.len() {
        return Err(Error::InvalidFormat(format!(
            "zstd frame decoded {written} bytes, expected {}",
            out.len()
        )));
    }
    Ok(())
}

/// Decode a compressed payload (`body` = optional dictionary + zstd frames) into `dst`
/// (`header.payload_length` bytes): frames in parallel, then the inverse `col_delta` transforms.
/// Frame content checksums (XXH64) catch corruption.
pub(super) fn decode_payload(
    header: &ArtifactHeader,
    body: &[u8],
    dst: &mut [u8],
) -> crate::Result<()> {
    let mode = header.compression.as_deref().unwrap_or("none");
    if !matches!(mode, "zstd" | "zstd_shuffle4" | "zstd_col_delta") {
        return Err(Error::InvalidFormat(format!(
            "unsupported compression {mode}"
        )));
    }
    let shuffled = mode != "zstd";
    let (dict, stream) = body
        .split_at_checked(header.zstd_dict_length)
        .ok_or_else(|| Error::InvalidFormat("zstd dictionary exceeds file".into()))?;
    // Legacy artifacts hold one frame spanning the whole payload.
    let (frame_bytes, sizes) = if header.zstd_frames.is_empty() {
        (dst.len(), vec![stream.len() as u64])
    } else {
        (header.zstd_frame_bytes as usize, header.zstd_frames.clone())
    };
    if frame_bytes == 0
        || !frame_bytes.is_multiple_of(4)
        || sizes.len() != dst.len().div_ceil(frame_bytes)
    {
        return Err(Error::InvalidFormat(
            "zstd frame table does not match payload".into(),
        ));
    }
    let mut frames = Vec::with_capacity(sizes.len());
    let mut rest = stream;
    for size in sizes {
        let (frame, tail) = rest
            .split_at_checked(size as usize)
            .ok_or_else(|| Error::InvalidFormat("zstd frame exceeds file".into()))?;
        frames.push(frame);
        rest = tail;
    }
    let parallel = frames.len() == 1;
    let jobs: Vec<(&[u8], &mut [u8])> = frames
        .into_iter()
        .zip(dst.chunks_mut(frame_bytes))
        .collect();
    let first_error = Mutex::new(None);
    par_each(jobs, |(src, out)| {
        if let Err(e) = decode_frame(src, out, dict, shuffled, parallel) {
            first_error
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get_or_insert(e);
        }
    });
    if let Some(e) = first_error
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner)
    {
        return Err(e);
    }
    if mode == "zstd_col_delta" {
        col_delta_post_decode_in_place(dst, &header.tensors)?;
    }
    Ok(())
}

/// Apply the lossless `zstd_col_delta` transforms to `canonical` and compress it into independent
/// `ZSTD_FRAME_BYTES` frames (byte-shuffled per frame) on every core; records the frame table in
/// `header` and returns the concatenated frames.
pub(super) fn encode_payload(
    header: &mut ArtifactHeader,
    mut canonical: Vec<u8>,
    level: i32,
) -> crate::Result<Vec<u8>> {
    col_delta_pre_encode_in_place(&mut canonical, &header.tensors);
    let chunks: Vec<&[u8]> = canonical.chunks(ZSTD_FRAME_BYTES).collect();
    let frames: Vec<Mutex<crate::Result<Vec<u8>>>> =
        chunks.iter().map(|_| Mutex::new(Ok(Vec::new()))).collect();
    par_for(chunks.len(), |i| {
        let frame = (|| {
            let mut encoder = zstd::bulk::Compressor::new(level)?;
            encoder.include_checksum(true)?;
            Ok(encoder.compress(&byte_shuffle4_encode(chunks[i]))?)
        })();
        *frames[i].lock().unwrap_or_else(PoisonError::into_inner) = frame;
    });
    let mut stream = Vec::new();
    let mut sizes = Vec::with_capacity(frames.len());
    for frame in frames {
        let frame = frame.into_inner().unwrap_or_else(PoisonError::into_inner)?;
        sizes.push(frame.len() as u64);
        stream.extend_from_slice(&frame);
    }
    header.compression = Some("zstd_col_delta".to_owned());
    header.zstd_dict_length = 0;
    header.zstd_frame_bytes = ZSTD_FRAME_BYTES as u64;
    header.zstd_frames = sizes;
    Ok(stream)
}

static HTTP_ZSTD_DICT_BYTES: LazyLock<Vec<u8>> = LazyLock::new(|| {
    let samples: &[&str] = &[
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}"#,
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{"content":"The"},"finish_reason":null}]}"#,
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{"content":" quick"},"finish_reason":null}]}"#,
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{"content":" brown"},"finish_reason":null}]}"#,
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{"content":" fox"},"finish_reason":null}]}"#,
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{"content":" jumps"},"finish_reason":null}]}"#,
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{"content":" over"},"finish_reason":null}]}"#,
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{"content":" the"},"finish_reason":null}]}"#,
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{"content":" lazy"},"finish_reason":null}]}"#,
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{"content":" dog."},"finish_reason":null}]}"#,
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{"content":"\n"},"finish_reason":null}]}"#,
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{"content":"Here"},"finish_reason":null}]}"#,
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{"content":" is"},"finish_reason":null}]}"#,
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{"content":" a"},"finish_reason":null}]}"#,
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{"content":" concise"},"finish_reason":null}]}"#,
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{"content":" answer"},"finish_reason":null}]}"#,
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{"content":": "},"finish_reason":null}]}"#,
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{"content":"42"},"finish_reason":null}]}"#,
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
        "data: [DONE]\n\n",
        r#"{"id":"chatcmpl-yowie","object":"chat.completion","model":"yowie-2b","choices":[{"index":0,"message":{"role":"assistant","content":"The answer is 42.","reasoning_content":"Let us compute step by step."},"finish_reason":"stop"}],"usage":{"prompt_tokens":32,"cached_prefix_tokens":24,"completion_tokens":16,"total_tokens":48},"telemetry":{"prefill_ms":4.2,"decode_ms":38.5,"prefill_tok_per_s":7619.0,"decode_tok_per_s":415.6,"speculative_rounds":4,"drafted_tokens":16,"accepted_tokens":12,"ngram_accepted_tokens":8}}"#,
        r#"{"id":"chatcmpl-yowie","object":"chat.completion","model":"yowie-2b","choices":[{"index":0,"message":{"role":"assistant","content":"Hello! How can I help you today?","reasoning_content":null},"finish_reason":"stop"}],"usage":{"prompt_tokens":18,"cached_prefix_tokens":14,"completion_tokens":9,"total_tokens":27},"telemetry":{"prefill_ms":2.1,"decode_ms":19.4,"prefill_tok_per_s":8571.4,"decode_tok_per_s":463.9,"speculative_rounds":2,"drafted_tokens":8,"accepted_tokens":7,"ngram_accepted_tokens":3}}"#,
        r#"{"id":"chatcmpl-yowie","object":"chat.completion","model":"yowie-2b","choices":[{"index":0,"message":{"role":"assistant","content":"```rust\nfn main() {\n    println!(\"Hello, world!\");\n}\n```","reasoning_content":"Writing a minimal Rust main function."},"finish_reason":"stop"}],"usage":{"prompt_tokens":45,"cached_prefix_tokens":30,"completion_tokens":28,"total_tokens":73},"telemetry":{"prefill_ms":5.8,"decode_ms":64.1,"prefill_tok_per_s":7758.6,"decode_tok_per_s":436.8,"speculative_rounds":6,"drafted_tokens":24,"accepted_tokens":20,"ngram_accepted_tokens":10}}"#,
        r#"{"id":"chatcmpl-yowie","object":"chat.completion","model":"yowie-2b","choices":[{"index":0,"message":{"role":"assistant","content":"This image shows a high-resolution diagram with three interconnected modules.","reasoning_content":"Inspecting the visual layout and labels."},"finish_reason":"stop"}],"usage":{"prompt_tokens":128,"cached_prefix_tokens":0,"completion_tokens":22,"total_tokens":150},"telemetry":{"prefill_ms":18.5,"decode_ms":51.2,"prefill_tok_per_s":6918.9,"decode_tok_per_s":429.7,"speculative_rounds":5,"drafted_tokens":20,"accepted_tokens":16,"ngram_accepted_tokens":4}}"#,
        r#"{"object":"list","data":[{"id":"yowie-2b","object":"model","owned_by":"yowie"}]}"#,
        r#"{"status":"ok","model":"yowie-2b","device":"Apple M2","ane":{"enabled":true}}"#,
        r#"{"error":{"message":"prompt cannot be empty","type":"invalid_request_error"}}"#,
        r#"{"error":{"message":"unknown route; use GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/systemone, or POST /v1/embeddings","type":"invalid_request_error"}}"#,
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{"content":"<think>\n"},"finish_reason":null}]}"#,
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{"content":"</think>\n"},"finish_reason":null}]}"#,
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{"content":"1. First step\n2. Second step\n"},"finish_reason":null}]}"#,
        r#"data: {"id":"chatcmpl-yowie","object":"chat.completion.chunk","model":"yowie-2b","choices":[{"index":0,"delta":{"content":"{\"result\":true,\"score\":0.99}"},"finish_reason":null}]}"#,
    ];
    let mut repeated = Vec::with_capacity(samples.len() * 8);
    for _ in 0..8 {
        for &s in samples {
            repeated.push(s.as_bytes());
        }
    }
    zstd::dict::from_samples(&repeated, 8192).unwrap_or_default()
});

/// Return a pre-trained ~8 KiB Zstandard dictionary optimized for `OpenAI` `/v1/chat/completions` JSON & SSE responses.
#[must_use]
pub fn http_zstd_dict() -> &'static [u8] {
    &HTTP_ZSTD_DICT_BYTES
}

/// Compress `data` with Zstandard at `level`, optionally using a pre-trained `dict`.
pub fn zstd_compress_with_dict(data: &[u8], dict: &[u8], level: i32) -> crate::Result<Vec<u8>> {
    if dict.is_empty() {
        return Ok(zstd::stream::encode_all(data, level)?);
    }
    let mut enc = zstd::stream::write::Encoder::with_dictionary(Vec::new(), level, dict)?;
    enc.write_all(data)?;
    Ok(enc.finish()?)
}

/// Decompress Zstandard `data`, optionally using a pre-trained `dict`, refusing output over
/// `limit` bytes (stops decoding at `limit + 1`, so a decompression bomb never allocates more).
pub fn zstd_decompress_with_dict(data: &[u8], dict: &[u8], limit: usize) -> crate::Result<Vec<u8>> {
    let dec = zstd::stream::read::Decoder::with_dictionary(data, dict)?;
    let mut out = Vec::new();
    dec.take(limit as u64 + 1).read_to_end(&mut out)?;
    if out.len() > limit {
        return Err(Error::InvalidArgument(format!(
            "zstd output exceeds {limit} bytes"
        )));
    }
    Ok(out)
}
