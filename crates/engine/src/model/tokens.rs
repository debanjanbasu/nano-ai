use super::{
    Error, FENCE_BARE_ID, FENCE_NEWLINE_ID, MetalBuffer, YowieEngine, Rope, SCORE_ROWS,
    THINK_END_ID, THINK_START_ID, TOOL_CALL_START_ID, TokenScore, VOCAB, block_on_future,
    row_score, thread,
};

impl YowieEngine {
    /// Teacher-forced scoring of `ids` from an empty context, one entry per position. Backs the
    /// `OpenAI` `/v1/completions` `echo` + `logprobs` mode that evaluation harnesses use.
    pub fn score_tokens(&mut self, ids: &[u32]) -> crate::Result<Vec<TokenScore>> {
        block_on_future(self.score_tokens_async(ids))
    }

    /// Async twin of `score_tokens`.
    pub async fn score_tokens_async(&mut self, ids: &[u32]) -> crate::Result<Vec<TokenScore>> {
        if ids.is_empty() || ids.iter().any(|&id| id as usize >= VOCAB) {
            return Err(Error::InvalidArgument(
                "ids must be 1+ token ids below the vocab size".into(),
            ));
        }
        let rows = self.profile.prefill_rows.min(SCORE_ROWS);
        let mut logits = match self.score_logits.take() {
            Some(buf) => buf,
            None => MetalBuffer::empty(self.ctx.device(), rows * VOCAB * 4)?,
        };
        // Generation keeps its small buffer; scoring borrows the wide one and always swaps back.
        std::mem::swap(&mut self.logits, &mut logits);
        self.reset();
        let scores = self.score_blocks_async(ids, rows).await;
        std::mem::swap(&mut self.logits, &mut logits);
        self.score_logits = Some(logits);
        self.reset();
        scores
    }

    #[expect(unsafe_code)]
    pub(super) async fn score_blocks_async(
        &mut self,
        ids: &[u32],
        rows: usize,
    ) -> crate::Result<Vec<TokenScore>> {
        let threads = thread::available_parallelism().map_or(1, std::num::NonZero::get);
        let empty = TokenScore { top: 0 };
        let mut scores = vec![empty; ids.len()];
        for (b, block) in ids.chunks(rows).enumerate() {
            self.forward_step_async(
                Some(block),
                block.len(),
                Rope::Text(0),
                false,
                block.len(),
                0,
            )
            .await?;
            self.position += block.len();
            let logits = unsafe { &self.logits.as_slice::<f32>()[..block.len() * VOCAB] };
            let out = &mut scores[b * rows..b * rows + block.len()];
            // Single-threaded, these row statistics cost about as much as the GPU pass itself.
            let per = block.len().div_ceil(threads);
            thread::scope(|s| {
                for (out, chunk) in out.chunks_mut(per).zip(logits.chunks(per * VOCAB)) {
                    s.spawn(move || {
                        for (score, row) in out.iter_mut().zip(chunk.as_chunks::<VOCAB>().0) {
                            *score = row_score(row);
                        }
                    });
                }
            });
        }
        Ok(scores)
    }

    pub fn encode_text(&self, text: &str) -> crate::Result<Vec<u32>> {
        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| Error::Tokenizer("no tokenizer loaded".into()))?;
        Ok(tok.encode(text))
    }

    /// Whether `id` decodes to visible text: ordinary tokens plus the non-special added tokens
    /// (`<tool_call>`, `</tool_call>`, fim, `<tool_response>`, `<think>`, `</think>`).
    const fn is_text_token(id: u32) -> bool {
        id < 248_044 || matches!(id, 248_058..=248_069)
    }

    /// Decode token IDs to UTF-8 text, dropping special tokens.
    pub fn decode_tokens(&self, ids: &[u32]) -> crate::Result<String> {
        let Some(tok) = &self.tokenizer else {
            return Ok(format!("{ids:?}"));
        };
        let filtered: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|&id| Self::is_text_token(id))
            .collect();
        Ok(tok.decode(&filtered))
    }

    /// Split `generated` tokens at the first `</think>` (`248_069`) when thinking is active.
    pub fn split_reasoning_and_text(&self, ids: &[u32]) -> crate::Result<(Option<String>, String)> {
        if let Some(end_pos) = ids.iter().position(|&id| id == THINK_END_ID) {
            let think_slice = ids[..end_pos]
                .iter()
                .copied()
                .filter(|&id| id != THINK_START_ID && id != THINK_END_ID)
                .collect::<Vec<_>>();
            let answer_slice = ids[end_pos + 1..]
                .iter()
                .copied()
                .filter(|&id| id != THINK_START_ID && id != THINK_END_ID)
                .collect::<Vec<_>>();
            let reasoning = self.decode_tokens(&think_slice)?;
            let answer = self.decode_tokens(&answer_slice)?;
            let r_trimmed = reasoning.trim().to_owned();
            Ok((
                (!r_trimmed.is_empty()).then_some(r_trimmed),
                answer.trim_start().to_owned(),
            ))
        } else if let Some(split_pos) = ids
            .iter()
            .position(|&id| matches!(id, TOOL_CALL_START_ID | FENCE_NEWLINE_ID | FENCE_BARE_ID))
        {
            let think_slice = ids[..split_pos]
                .iter()
                .copied()
                .filter(|&id| id != THINK_START_ID && id != THINK_END_ID)
                .collect::<Vec<_>>();
            let answer_slice = ids[split_pos..]
                .iter()
                .copied()
                .filter(|&id| id != THINK_START_ID && id != THINK_END_ID)
                .collect::<Vec<_>>();
            let reasoning = self.decode_tokens(&think_slice)?;
            let answer = self.decode_tokens(&answer_slice)?;
            let r_trimmed = reasoning.trim().to_owned();
            Ok((
                (!r_trimmed.is_empty()).then_some(r_trimmed),
                answer.trim_start().to_owned(),
            ))
        } else {
            Ok((None, self.decode_tokens(ids)?))
        }
    }

    /// Incrementally decode token `id` (whole UTF-8 characters only), keeping `<think>` and `</think>` visible.
    pub(super) fn stream_token_piece(&self, pending: &mut Vec<u8>, id: u32) -> Option<String> {
        let tok = self.tokenizer.as_ref()?;
        if !Self::is_text_token(id) {
            return None;
        }
        tok.stream_piece(pending, id)
    }

    /// Flush bytes left in the streaming decoder at end of generation: decode whatever complete
    /// code points remain and emit U+FFFD for a trailing partial or invalid sequence.
    pub(super) fn flush_stream_state(pending: &mut Vec<u8>) -> Option<String> {
        if pending.is_empty() {
            return None;
        }
        let bytes = std::mem::take(pending);
        let text = String::from_utf8_lossy(&bytes).into_owned();
        if text.is_empty() { None } else { Some(text) }
    }
}
