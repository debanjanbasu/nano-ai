//! OpenAI-compatible HTTP/1.1 inference server for **`Yowie-2B`**:
//! - `GET  /health`
//! - `GET  /v1/models`
//! - `POST /v1/chat/completions` (streaming SSE & non-streaming JSON, text + base64 images)
//! - `POST /v1/systemone` (`TypeSafe` Choice/Noul/Score decisions with lazy System One `LoRA`)
//! - `POST /v1/embeddings` (Matryoshka `64..=2048d` multimodal embeddings)

mod body;
mod http;
mod routes;
mod serve;
mod stream;

pub use serve::run_serve;

#[cfg(test)]
mod tests;
