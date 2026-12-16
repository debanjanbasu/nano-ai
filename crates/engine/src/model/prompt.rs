use super::{BufferCopyRequest, CommandBatch, EPSILON, YowieEngine, Rope, WIDTH, block_on_future};

impl YowieEngine {
    /// Format a single-turn user prompt using `Yowie-2B`'s chat template (maximum thinking enabled).
    #[must_use]
    pub fn format_chat_prompt(prompt: &str) -> String {
        Self::format_chat_prompt_with_system(Self::DEFAULT_SYSTEM_PROMPT, prompt)
    }

    /// Format a single-turn user prompt with a custom `system_prompt`.
    #[must_use]
    pub fn format_chat_prompt_with_system(system_prompt: &str, prompt: &str) -> String {
        Self::format_chat_messages(
            &[(String::from("user"), String::from(prompt))],
            Some(system_prompt),
        )
    }

    /// Format `messages` (`(role, content)` pairs) using `Yowie-2B`'s chat template,
    /// always leaving `<think>` open for the assistant. `system` overrides the default
    /// system prompt; a `system`-role entry replaces it (and is emitted in order), and
    /// the effective system block is emitted before the first non-system message (or at
    /// the end when there is none).
    #[must_use]
    pub fn format_chat_messages(messages: &[(String, String)], system: Option<&str>) -> String {
        let mut system_prompt = system.unwrap_or(Self::DEFAULT_SYSTEM_PROMPT).to_owned();
        let mut saw_system = false;
        let mut formatted = String::new();
        for (role, content) in messages {
            use std::fmt::Write as _;
            if role == "system" {
                system_prompt.clone_from(content);
                saw_system = true;
                let _ = write!(formatted, "<|im_start|>system\n{content}<|im_end|>\n");
            } else {
                if !saw_system {
                    saw_system = true;
                    let _ = write!(formatted, "<|im_start|>system\n{system_prompt}<|im_end|>\n");
                }
                let _ = write!(formatted, "<|im_start|>{role}\n{content}<|im_end|>\n");
            }
        }
        if !saw_system {
            use std::fmt::Write as _;
            let _ = write!(formatted, "<|im_start|>system\n{system_prompt}<|im_end|>\n");
        }
        formatted.push_str("<|im_start|>assistant\n<think>\n");
        formatted
    }

    /// Pre-prefill and pin a shared `prefix_text` (e.g. a system prompt + shared context) in `PrefixCache`
    /// so all subsequent agent prompts starting with `prefix_text` skip prefilling it!
    pub fn warm_prefix_cache(&mut self, prefix_text: &str) -> crate::Result<usize> {
        block_on_future(self.warm_prefix_cache_async(prefix_text))
    }

    /// Async twin of `warm_prefix_cache`: every GPU step is awaited, never waited on.
    pub async fn warm_prefix_cache_async(&mut self, prefix_text: &str) -> crate::Result<usize> {
        let ids = self.encode_text(prefix_text)?;
        if ids.len() < 8 {
            return Ok(0);
        }
        self.prefill_prefix_async(&ids).await?;
        // Best-effort: the prefix stays resident even when no checkpoint fits.
        let _ = self.save_prefix_checkpoint_async(&ids, true).await;
        Ok(ids.len())
    }

    /// Prefill `ids` into the resident state without saving a checkpoint, reusing the resident
    /// tokens or a checkpoint for any shared prefix, so a prompt that extends `ids` (the user's
    /// text so far, while they type) only prefills its remainder.
    pub async fn prefill_prefix_async(&mut self, ids: &[u32]) -> crate::Result<()> {
        if self.position == ids.len() && self.active_tokens == ids {
            return Ok(());
        }
        let mut start = self.restore_or_advance_prefix_async(ids).await?;
        while start < ids.len() {
            let end = (start + self.profile.prefill_rows).min(ids.len());
            let chunk = &ids[start..end];
            let is_last = end == ids.len();
            self.forward_step_async(
                Some(chunk),
                chunk.len(),
                Rope::Text(self.rope_delta),
                false,
                0,
                0,
            )
            .await?;
            self.position += chunk.len();
            self.active_tokens.extend_from_slice(chunk);
            if self.mtp.is_some()
                && !self.nvme_kv.has_spilled()
                && self.mtp_pos == start
                && end <= self.kv_capacity
            {
                let payload = self.artifact.payload_buffer.clone();
                let chunk_len = chunk.len();
                let mut mtp_batch = CommandBatch::new(&self.ctx)?;
                self.ops.rms_norm(
                    &mut mtp_batch,
                    &self.hidden,
                    &payload,
                    self.final_norm,
                    &self.normed,
                    WIDTH as u32,
                    chunk_len as u32,
                    EPSILON,
                );
                mtp_batch.blit_buffer_copies([BufferCopyRequest {
                    source: &self.normed,
                    source_offset: (chunk_len - 1) * WIDTH * 4,
                    destination: &self.mtp_h_buf,
                    destination_offset: 0,
                    size: WIDTH * 4,
                }])?;
                let normed_buf = self.normed.clone();
                if is_last {
                    if chunk_len >= 2 {
                        self.encode_mtp_step(
                            &mut mtp_batch,
                            &ids[start + 1..end],
                            None,
                            (&normed_buf, 0),
                            start,
                            false,
                            0,
                        )?;
                    }
                    mtp_batch.commit_and_await().await?;
                    self.mtp_pos = end.saturating_sub(1);
                } else {
                    self.encode_mtp_step(
                        &mut mtp_batch,
                        &ids[start + 1..=end],
                        None,
                        (&normed_buf, 0),
                        start,
                        false,
                        0,
                    )?;
                    mtp_batch.commit_and_await().await?;
                    self.mtp_pos = end;
                }
            }
            start = end;
        }
        Ok(())
    }
}
