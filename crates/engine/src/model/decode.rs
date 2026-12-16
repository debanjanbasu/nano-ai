use super::{
    BufferCopyRequest, CommandBatch, EPSILON, Error, GenerationReport, IMAGE_TOKEN_ID, Instant,
    LOOP_CONFIRM_HITS, LOOP_THINK_FLOOR, MAX_CONTEXT_TOKENS, MAX_VERIFY_TOKENS, MTP_MAX_DRAFTS,
    NATIVE_CONTEXT_TOKENS, YowieEngine, PendingDrafts, PreparedImage, Rope, Sampler, SamplingParams,
    THINK_END_ID, THINK_START_ID, TOOL_CALL_START_ID, VOCAB, WIDTH, check_greedy_token,
    detect_degenerate_cycle, lookup_ngram_draft_adaptive,
};

impl YowieEngine {
    /// Asynchronously prefill and decode `prompt_ids`, awaiting GPU completion through Metal 4
    /// commit feedback.
    pub async fn generate_ids_streaming_async(
        &mut self,
        prompt_ids: &[u32],
        params: SamplingParams,
        on_piece: impl FnMut(&str),
    ) -> crate::Result<GenerationReport> {
        self.generate_ids_streaming_async_stoppable(prompt_ids, params, on_piece, || false)
            .await
    }

    pub(super) async fn generate_ids_streaming_async_stoppable(
        &mut self,
        prompt_ids: &[u32],
        params: SamplingParams,
        mut on_piece: impl FnMut(&str),
        mut should_stop: impl FnMut() -> bool,
    ) -> crate::Result<GenerationReport> {
        if prompt_ids.is_empty() {
            return Err(Error::InvalidArgument("prompt_ids cannot be empty".into()));
        }
        if prompt_ids.iter().any(|&id| id as usize >= VOCAB) {
            return Err(Error::InvalidArgument(
                "prompt_ids contain an id >= vocab size".into(),
            ));
        }
        let mut sampler = Sampler::new(params);
        let t_prefill_start = Instant::now();
        // Restore longest matching prefix checkpoint (or zero-copy resident continuation), then
        // prefill remaining tokens in chunks with automatic milestone checkpointing.
        let mut reused = self.restore_or_advance_prefix_async(prompt_ids).await?;
        // YaRN factor derives only from the actual prompt length (never a planned
        // generation budget): set it before the first prefill read so every chunk
        // sees one consistent factor; `ensure_kv_capacity` only ever raises it.
        if prompt_ids.len() > NATIVE_CONTEXT_TOKENS as usize {
            self.yarn_factor =
                ((prompt_ids.len() as f32) / (NATIVE_CONTEXT_TOKENS as f32)).clamp(1.0, 4.0);
        }
        // Grow KV once for the known prompt length (capped at the hot window) instead of
        // doubling from 1,024 mid-prefill and blitting the accumulated cache at every step.
        self.ensure_kv_capacity(prompt_ids.len().min(self.profile.hot_kv_capacity))?;
        let milestones = self.prefill_milestones(prompt_ids);
        let mut start = reused;
        let mut last_chunk_start = start;
        while start < prompt_ids.len() {
            if should_stop() {
                self.active_tokens = prompt_ids[..self.position.min(prompt_ids.len())].to_vec();
                let generated: Vec<u32> = Vec::new();
                let (reasoning_text, text) = self.split_reasoning_and_text(&generated)?;
                let prefill_ms = t_prefill_start.elapsed().as_secs_f64() * 1000.0;
                return Ok(GenerationReport {
                    text,
                    reasoning_text,
                    prompt_tokens: prompt_ids.len(),
                    cached_prefix_tokens: reused,
                    generated_tokens: 0,
                    #[cfg(test)]
                    token_ids: generated,
                    prefill_ms,
                    decode_ms: 0.0,
                    prefill_tok_per_s: (prompt_ids.len() as f64) / (prefill_ms / 1000.0).max(1e-6),
                    decode_tok_per_s: 0.0,
                    speculative_rounds: 0,
                    drafted_tokens: 0,
                    accepted_tokens: 0,
                    ngram_accepted_tokens: 0,
                    decode_encode_ms: 0.0,
                    decode_cpu_ms: 0.0,
                    decode_dispatches: 0,
                });
            }
            last_chunk_start = start;
            let mut end = (start + self.profile.prefill_rows).min(prompt_ids.len());
            let mut hit_milestone = None;
            for &(m_pos, pinned) in &milestones {
                if m_pos > start
                    && m_pos < end
                    && !self
                        .prefix_cache
                        .iter()
                        .any(|ckpt| ckpt.tokens == prompt_ids[..m_pos])
                {
                    end = m_pos;
                    hit_milestone = Some((m_pos, pinned));
                    break;
                }
            }
            let chunk = &prompt_ids[start..end];
            let is_last = end == prompt_ids.len();
            self.dry_scratch.clear();
            match self
                .forward_step_async(
                    Some(chunk),
                    chunk.len(),
                    Rope::Text(self.rope_delta),
                    false,
                    usize::from(is_last),
                    if is_last { sampler.active_top_k() } else { 0 },
                )
                .await
            {
                Ok(()) => {}
                // The ANE failed (now off) and the engine was reset: prefill it all again on the GPU.
                Err(Error::AneFailed) => {
                    (start, reused) = (0, 0);
                    continue;
                }
                Err(e) => return Err(e),
            }
            self.position += chunk.len();
            self.active_tokens.extend_from_slice(chunk);
            if !is_last
                && self.mtp.is_some()
                && !self.nvme_kv.has_spilled()
                && self.mtp_pos == start
                && end <= self.kv_capacity
            {
                // Warm MTP KV cache for this non-final prefill chunk (`prompt_ids[start+1..=end]`)
                // and stash `h_post[end-1]` in `mtp_h_buf[0]` for milestone checkpointing.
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
                self.encode_mtp_step(
                    &mut mtp_batch,
                    &prompt_ids[start + 1..=end],
                    None,
                    (&normed_buf, 0),
                    start,
                    false,
                    0,
                )?;
                mtp_batch.commit_and_await().await?;
                self.mtp_pos = end;
            }
            if let Some((m_pos, pinned)) = hit_milestone
                && !is_last
            {
                // Best-effort: a checkpoint that cannot be made only costs a later prefill.
                let _ = self
                    .save_prefix_checkpoint_async(&prompt_ids[..m_pos], pinned)
                    .await;
            }
            start = end;
        }
        self.decode_from_prefilled_logits_async_stoppable(
            prompt_ids,
            reused,
            t_prefill_start.elapsed().as_secs_f64() * 1000.0,
            Some(last_chunk_start),
            &mut sampler,
            &mut on_piece,
            &mut should_stop,
        )
        .await
    }

    pub(super) async fn decode_from_prefilled_logits_async_stoppable(
        &mut self,
        prompt_ids: &[u32],
        cached_prefix_tokens: usize,
        prefill_ms: f64,
        mtp_final_chunk_start: Option<usize>,
        sampler: &mut Sampler,
        on_piece: &mut impl FnMut(&str),
        mut should_stop: impl FnMut() -> bool,
    ) -> crate::Result<GenerationReport> {
        let max_new_tokens = MAX_CONTEXT_TOKENS
            .saturating_sub(self.position)
            .min(sampler.max_new_tokens());
        if max_new_tokens == 0 {
            self.active_tokens = prompt_ids[..self.position.min(prompt_ids.len())].to_vec();
            let generated: Vec<u32> = Vec::new();
            let (reasoning_text, text) = self.split_reasoning_and_text(&generated)?;
            return Ok(GenerationReport {
                text,
                reasoning_text,
                prompt_tokens: prompt_ids.len(),
                cached_prefix_tokens,
                generated_tokens: 0,
                #[cfg(test)]
                token_ids: generated,
                prefill_ms,
                decode_ms: 0.0,
                prefill_tok_per_s: (prompt_ids.len() as f64) / (prefill_ms / 1000.0).max(1e-6),
                decode_tok_per_s: 0.0,
                speculative_rounds: 0,
                drafted_tokens: 0,
                accepted_tokens: 0,
                ngram_accepted_tokens: 0,
                decode_encode_ms: 0.0,
                decode_cpu_ms: 0.0,
                decode_dispatches: 0,
            });
        }
        let mut history = prompt_ids.to_vec();
        let mut stream_state = Vec::new();
        self.rep_penalty = 1.0;
        self.recent_token_counts.clear();
        // The template leaves `<think>` open for reasoning or closes it up front (`<think>\n\n</think>`).
        let thinking_open = prompt_ids.iter().rposition(|&id| id == THINK_START_ID)
            > prompt_ids.iter().rposition(|&id| id == THINK_END_ID);
        // Official Yowie-2B coding/VL thinking profile (`temperature=0.6, top_p=0.95, top_k=20,
        // presence_penalty=0.0`); verbatim loops are handled by DRY (`match_len >= 6`) + cycle guard.
        self.presence_penalty = 0.0;
        let prompt_len = prompt_ids.len();
        let anchor_only = [*prompt_ids.last().unwrap_or(&0)];
        self.build_dry_penalties(&history, &anchor_only, thinking_open, prompt_len);
        let first_top_k = sampler.active_top_k();
        let first = if !self.dry_scratch.is_empty() {
            let freq_pen = 0.10_f32;
            let fut = {
                let mut batch = CommandBatch::new(&self.ctx)?;
                self.sampling.encode_repetition_penalty(
                    &mut batch,
                    &self.logits,
                    0,
                    &self.dry_scratch,
                    VOCAB,
                    1,
                    self.rep_penalty,
                    freq_pen,
                    self.presence_penalty,
                );
                if first_top_k == 1 {
                    self.sampling
                        .encode_greedy_rows(&mut batch, &self.logits, 0, VOCAB, 1)?;
                } else {
                    self.sampling.encode_topk_rows(
                        &mut batch,
                        &self.logits,
                        0,
                        VOCAB,
                        1,
                        first_top_k,
                    )?;
                }
                batch.commit_and_await()
            };
            fut.await?;
            if first_top_k == 1 {
                let token_id = check_greedy_token(self.sampling.read_greedy_row0().best_id)?;
                crate::sampler::SamplingResult {
                    token_id,
                    is_eos: sampler.is_eos(token_id),
                }
            } else {
                sampler.select_from_candidates(self.sampling.read_topk_row(0, first_top_k))
            }
        } else if first_top_k == 1 {
            let token_id = check_greedy_token(self.sampling.read_greedy_row0().best_id)?;
            crate::sampler::SamplingResult {
                token_id,
                is_eos: sampler.is_eos(token_id),
            }
        } else {
            sampler.select_from_candidates(self.sampling.read_topk_row(0, first_top_k))
        };
        let mut generated = vec![first.token_id];
        history.push(first.token_id);
        self.record_recent_token(first.token_id, 1);
        if !first.is_eos
            && let Some(piece) = self.stream_token_piece(&mut stream_state, first.token_id)
        {
            on_piece(&piece);
        }
        if first.is_eos || max_new_tokens <= 1 || should_stop() {
            if let Some(piece) = Self::flush_stream_state(&mut stream_state) {
                on_piece(&piece);
            }
            self.active_tokens = prompt_ids[..self.position.min(prompt_ids.len())].to_vec();
            let (reasoning_text, text) = self.split_reasoning_and_text(&generated)?;
            return Ok(GenerationReport {
                text,
                reasoning_text,
                prompt_tokens: prompt_ids.len(),
                cached_prefix_tokens,
                generated_tokens: generated.len(),
                #[cfg(test)]
                token_ids: generated,
                prefill_ms,
                decode_ms: 0.0,
                prefill_tok_per_s: (prompt_ids.len() as f64) / (prefill_ms / 1000.0).max(1e-6),
                decode_tok_per_s: 0.0,
                speculative_rounds: 0,
                drafted_tokens: 0,
                accepted_tokens: 0,
                ngram_accepted_tokens: 0,
                decode_encode_ms: 0.0,
                decode_cpu_ms: 0.0,
                decode_dispatches: 0,
            });
        }

        let t_decode_start = Instant::now();
        self.last_encode_ms = 0.0;
        self.last_dispatches = 0;
        self.last_cpu_ms = 0.0;
        let mut speculative_rounds = 0_usize;
        let mut drafted_tokens = 0_usize;
        let mut accepted_tokens = 0_usize;
        let mut ngram_accepted_tokens = 0_usize;
        let mut pending_drafts: Option<PendingDrafts> = None;
        let mut ngram_ema = 0.5_f32;
        let mut closed_thinking = !thinking_open || first.token_id == THINK_END_ID;
        if closed_thinking {
            self.rep_penalty = sampler.repetition_penalty();
            self.presence_penalty = 0.0;
            self.recent_token_counts.clear();
        }
        // Always run maximum uninterrupted `<think>` reasoning until EOS/stop/context-full.
        // Intervene with a graceful boundary-aligned `</think>` close only when
        // `dry_scratch_has_loop()` confirms `LOOP_CONFIRM_HITS` verbatim n-gram repeats
        // (`>= 8` tokens) past `LOOP_THINK_FLOOR` (breaking thinking spirals without truncating
        // genuine deep reasoning).
        let mut loop_hits = 0_usize;
        let mut loop_triggered_at: Option<usize> = None;
        let mut mtp_synced = false;
        if let Some(last_start) = mtp_final_chunk_start
            && self.mtp.is_some()
            && !self.nvme_kv.has_spilled()
            && self.mtp_pos == last_start
            && self.position + MTP_MAX_DRAFTS + 2 <= self.profile.hot_kv_capacity
        {
            self.ensure_kv_capacity(self.position + MTP_MAX_DRAFTS + 2)?;
            if !self.nvme_kv.has_spilled() && self.position + MTP_MAX_DRAFTS + 2 <= self.kv_capacity
            {
                let chunk_len = prompt_ids.len() - last_start;
                let mut sync_toks = Vec::with_capacity(chunk_len);
                sync_toks.extend_from_slice(&prompt_ids[last_start + 1..]);
                sync_toks.push(first.token_id);
                let top_k = sampler.active_top_k();
                let gpu_params = sampler.gpu_sample_params();
                let payload = self.artifact.payload_buffer.clone();
                let rem = max_new_tokens.saturating_sub(generated.len());
                let max_d = rem.saturating_sub(1).min(MTP_MAX_DRAFTS);
                let chain_base = last_start + chunk_len;
                let max_chain = max_d
                    .saturating_sub(1)
                    .min(MTP_MAX_DRAFTS - 1)
                    .min(self.kv_capacity.saturating_sub(chain_base));
                let round_rows = usize::from(max_d >= 1) * (max_chain + 1);
                let fut = {
                    let mut batch = CommandBatch::new(&self.ctx)?;
                    self.ops.rms_norm(
                        &mut batch,
                        &self.hidden,
                        &payload,
                        self.final_norm,
                        &self.normed,
                        WIDTH as u32,
                        chunk_len as u32,
                        EPSILON,
                    );
                    let normed_buf = self.normed.clone();
                    let slice = self.encode_mtp_step(
                        &mut batch,
                        &sync_toks,
                        None,
                        (&normed_buf, 0),
                        last_start,
                        true,
                        0,
                    )?;
                    if round_rows > 0 {
                        self.encode_mtp_chain(
                            &mut batch, chain_base, max_chain, slice, top_k, gpu_params,
                        )?;
                    }
                    batch.commit_and_await()
                };
                fut.await?;
                self.mtp_pos = self.position;
                mtp_synced = true;
                if round_rows > 0 {
                    let (d_toks, d_dists) = self.read_mtp_round(sampler, top_k, round_rows);
                    for &t in &d_toks {
                        check_greedy_token(t)?;
                    }
                    pending_drafts = Some(PendingDrafts {
                        tokens: d_toks,
                        dists: d_dists,
                        is_mtp: true,
                        pre_verified: false,
                    });
                }
            }
        }
        // Reused `[anchor, drafts...]` verify-block buffer; `MAX_VERIFY_TOKENS + 1` rows is the
        // longest block a round can encode.
        let mut verify_block = Vec::with_capacity(MAX_VERIFY_TOKENS + 1);
        let mut think_checked = 0_usize;

        while generated.len() < max_new_tokens && !should_stop() {
            if !closed_thinking {
                // Monotonic cursor: by invariant no think-end exists before `think_checked`,
                // so only the unscanned tail needs checking (was an O(n) rescan per token).
                let hit = generated[think_checked..]
                    .iter()
                    .any(|&id| matches!(id, THINK_END_ID | TOOL_CALL_START_ID));
                think_checked = generated.len();
                if hit {
                    closed_thinking = true;
                    self.rep_penalty = sampler.repetition_penalty();
                    self.presence_penalty = 0.0;
                    self.recent_token_counts.clear();
                }
            }
            let anchor = *generated.last().unwrap_or(&0);
            let remaining = max_new_tokens - generated.len();
            let mut pre_verified = false;
            let mut is_mtp_draft = false;
            let mut draft_dists: Vec<Vec<(u32, f32)>> = Vec::new();
            let drafts = if let Some(p) = pending_drafts.take() {
                draft_dists = p.dists;
                is_mtp_draft = p.is_mtp;
                pre_verified = p.pre_verified;
                p.tokens
            } else if remaining > 1
                && !self.nvme_kv.has_spilled()
                && detect_degenerate_cycle(&history).is_none()
            {
                let t_cpu = Instant::now();
                let ng = lookup_ngram_draft_adaptive(&history, remaining.min(7), ngram_ema);
                self.last_cpu_ms = t_cpu.elapsed().as_secs_f64().mul_add(1e3, self.last_cpu_ms);
                ng
            } else {
                Vec::new()
            };

            if !drafts.is_empty() {
                speculative_rounds += 1;
                let draft_count = drafts.len();
                drafted_tokens += draft_count;
                let block = {
                    verify_block.clear();
                    verify_block.push(anchor);
                    verify_block.extend_from_slice(&drafts);
                    &*verify_block
                };

                let top_k = sampler.active_top_k();
                let gpu_params = sampler.gpu_sample_params();
                if pre_verified {
                    if !closed_thinking
                        && generated.len() >= LOOP_THINK_FLOOR
                        && self.dry_scratch_has_loop()
                    {
                        loop_hits += 1;
                        if loop_hits >= LOOP_CONFIRM_HITS && loop_triggered_at.is_none() {
                            loop_triggered_at = Some(generated.len());
                        }
                    }
                } else {
                    self.build_dry_penalties(&history, block, !closed_thinking, prompt_len);
                    if !closed_thinking {
                        if generated.len() >= LOOP_THINK_FLOOR && self.dry_scratch_has_loop() {
                            loop_hits += 1;
                            if loop_hits >= LOOP_CONFIRM_HITS && loop_triggered_at.is_none() {
                                loop_triggered_at = Some(generated.len());
                            }
                        }
                        let close_floor = loop_triggered_at;
                        if let Some(floor) = close_floor {
                            for (r, &prev_tok) in block.iter().enumerate() {
                                self.push_think_end_boost(
                                    r as u32,
                                    prev_tok,
                                    generated.len(),
                                    floor,
                                );
                            }
                        }
                    }
                    self.forward_step_async(
                        Some(block),
                        block.len(),
                        Rope::Text(self.rope_delta),
                        true,
                        block.len(),
                        top_k,
                    )
                    .await?;
                }
                let greedy_rows = (top_k == 1).then(|| self.sampling.read_greedy_rows(block.len()));
                let mut accepted = 0_usize;
                let mut hit_eos = false;
                for i in 0..draft_count {
                    let (ok, target_pick) = if let Some(rows) = greedy_rows.as_deref() {
                        let best = check_greedy_token(rows[i].best_id)?;
                        (best == drafts[i], best)
                    } else {
                        let q_dist = draft_dists.get(i).map_or(&[][..], Vec::as_slice);
                        let (acc, res) = sampler.verify_draft(
                            drafts[i],
                            q_dist,
                            self.sampling.read_topk_row(i, top_k),
                        );
                        (acc, res.token_id)
                    };
                    if ok {
                        accepted += 1;
                        generated.push(target_pick);
                        history.push(target_pick);
                        self.record_recent_token(target_pick, 1);
                        if sampler.is_eos(target_pick) {
                            hit_eos = true;
                            break;
                        }
                        if let Some(piece) = self.stream_token_piece(&mut stream_state, target_pick)
                        {
                            on_piece(&piece);
                        }
                        if generated.len() >= max_new_tokens || should_stop() {
                            hit_eos = true;
                            break;
                        }
                    } else {
                        generated.push(target_pick);
                        history.push(target_pick);
                        self.record_recent_token(target_pick, 1);
                        if sampler.is_eos(target_pick) {
                            hit_eos = true;
                        } else if let Some(piece) =
                            self.stream_token_piece(&mut stream_state, target_pick)
                        {
                            on_piece(&piece);
                        }
                        if should_stop() {
                            hit_eos = true;
                        }
                        break;
                    }
                }
                if !hit_eos && accepted == draft_count && generated.len() < max_new_tokens {
                    let (bonus, _bonus_ent) =
                        self.sample_row(sampler, draft_count, greedy_rows.as_deref());
                    let bonus = check_greedy_token(bonus)?;
                    generated.push(bonus);
                    history.push(bonus);
                    self.record_recent_token(bonus, 1);
                    if sampler.is_eos(bonus) {
                        hit_eos = true;
                    } else if let Some(piece) = self.stream_token_piece(&mut stream_state, bonus) {
                        on_piece(&piece);
                        if should_stop() {
                            hit_eos = true;
                        }
                    }
                }

                accepted_tokens += accepted;
                if !is_mtp_draft {
                    ngram_accepted_tokens += accepted;
                    ngram_ema = 0.2_f32
                        .mul_add(accepted as f32 / draft_count.max(1) as f32, 0.8 * ngram_ema);
                }

                let active_extra = if self.lt2.is_some() {
                    self.loop_depth.saturating_sub(1)
                } else {
                    0
                };
                if accepted == draft_count {
                    for rstate in &mut self.recurrent {
                        std::mem::swap(&mut rstate.state, &mut rstate.rollback_state);
                        std::mem::swap(&mut rstate.history, &mut rstate.rollback_history);
                    }
                    for pass in &mut self.lt2_recurrent[..active_extra] {
                        for rstate in pass {
                            std::mem::swap(&mut rstate.state, &mut rstate.rollback_state);
                            std::mem::swap(&mut rstate.history, &mut rstate.rollback_history);
                        }
                    }
                }
                let kept_len = if accepted == draft_count {
                    block.len()
                } else {
                    accepted + 1
                };
                if !hit_eos && generated.len() < max_new_tokens {
                    let kept_u32 = kept_len as u32;
                    let mut has_work = false;
                    let next_rem = max_new_tokens - generated.len();
                    let next_anchor = *generated.last().unwrap_or(&0);
                    let can_mtp_next = mtp_synced
                        && next_rem > 1
                        && !self.nvme_kv.has_spilled()
                        && self.position + kept_len + MTP_MAX_DRAFTS + 2
                            <= self.profile.hot_kv_capacity;
                    self.position += kept_len;
                    if can_mtp_next {
                        self.ensure_kv_capacity(self.position + MTP_MAX_DRAFTS + 2)?;
                    }
                    let use_mtp_next = can_mtp_next
                        && !self.nvme_kv.has_spilled()
                        && self.position + MTP_MAX_DRAFTS + 2 <= self.kv_capacity;
                    if !use_mtp_next {
                        mtp_synced = false;
                    }
                    let ng_cpu = if !use_mtp_next
                        && next_rem > 1
                        && !self.nvme_kv.has_spilled()
                        && detect_degenerate_cycle(&history).is_none()
                    {
                        lookup_ngram_draft_adaptive(&history, next_rem.min(7), ngram_ema)
                    } else {
                        Vec::new()
                    };
                    let fuse_verify = !use_mtp_next
                        && loop_triggered_at.is_none()
                        && sampler.is_greedy()
                        && !ng_cpu.is_empty();
                    let mut fused = false;
                    let mut mtp_round: Option<usize> = None;
                    let fut_opt = {
                        let mut batch = CommandBatch::new_concurrent(&self.ctx)?;
                        if accepted < draft_count {
                            has_work = true;
                            batch.independent(|batch| {
                                for rstate in &self.recurrent {
                                    self.ops.gdn_replay_state_only(
                                        batch,
                                        &rstate.tape_qkv,
                                        &rstate.tape_convolved,
                                        &rstate.tape_decay,
                                        &rstate.tape_beta,
                                        &rstate.history,
                                        &rstate.rollback_history,
                                        &rstate.state,
                                        &rstate.rollback_state,
                                        kept_u32,
                                    );
                                }
                                for pass in &self.lt2_recurrent[..active_extra] {
                                    for rstate in pass {
                                        self.ops.gdn_replay_state_only(
                                            batch,
                                            &rstate.tape_qkv,
                                            &rstate.tape_convolved,
                                            &rstate.tape_decay,
                                            &rstate.tape_beta,
                                            &rstate.history,
                                            &rstate.rollback_history,
                                            &rstate.state,
                                            &rstate.rollback_state,
                                            kept_u32,
                                        );
                                    }
                                }
                                Ok::<(), yowie_metal::Error>(())
                            })?;
                            for rstate in &mut self.recurrent {
                                std::mem::swap(&mut rstate.state, &mut rstate.rollback_state);
                                std::mem::swap(&mut rstate.history, &mut rstate.rollback_history);
                            }
                            for pass in &mut self.lt2_recurrent[..active_extra] {
                                for rstate in pass {
                                    std::mem::swap(&mut rstate.state, &mut rstate.rollback_state);
                                    std::mem::swap(
                                        &mut rstate.history,
                                        &mut rstate.rollback_history,
                                    );
                                }
                            }
                        }
                        if use_mtp_next {
                            let mut sync_toks = Vec::with_capacity(kept_len);
                            sync_toks.extend_from_slice(&drafts[..accepted]);
                            sync_toks.push(next_anchor);
                            let h_buf = self.mtp_h_buf.clone();
                            let slot = self.mtp_pos;
                            let chain_base = slot + kept_len;
                            let max_d = next_rem.saturating_sub(1).min(MTP_MAX_DRAFTS);
                            let max_chain = max_d
                                .saturating_sub(1)
                                .min(MTP_MAX_DRAFTS - 1)
                                .min(self.kv_capacity.saturating_sub(chain_base));
                            let slice = self.encode_mtp_step(
                                &mut batch,
                                &sync_toks,
                                None,
                                (&h_buf, 0),
                                slot,
                                true,
                                0,
                            )?;
                            mtp_round = (max_d >= 1)
                                .then(|| {
                                    self.encode_mtp_chain(
                                        &mut batch, chain_base, max_chain, slice, top_k, gpu_params,
                                    )
                                })
                                .transpose()?;
                            self.mtp_pos += kept_len;
                            Some(batch.commit_and_await())
                        } else if fuse_verify {
                            let rows = 1 + ng_cpu.len();
                            batch.submit_and_renew()?;
                            verify_block.clear();
                            verify_block.push(next_anchor);
                            verify_block.extend_from_slice(&ng_cpu);
                            self.build_dry_penalties(
                                &history,
                                &verify_block,
                                !closed_thinking,
                                prompt_len,
                            );
                            self.encode_embed_tokens(&mut batch, &verify_block);
                            let (verify_batch, _) = {
                                let t = Instant::now();
                                let r = self.encode_forward_step(
                                    Some(batch),
                                    None,
                                    rows,
                                    Rope::Text(self.rope_delta),
                                    true,
                                    rows,
                                    sampler.active_top_k(),
                                    false,
                                )?;
                                self.last_encode_ms =
                                    t.elapsed().as_secs_f64().mul_add(1e3, self.last_encode_ms);
                                self.last_dispatches += u64::from(r.0.dispatch_count());
                                r
                            };
                            fused = true;
                            Some(verify_batch.commit_and_await())
                        } else {
                            has_work.then(|| batch.commit_and_await())
                        }
                    };
                    if let Some(fut) = fut_opt {
                        fut.await?;
                    }
                    if use_mtp_next {
                        if let Some(n) = mtp_round {
                            let (d_toks, d_dists) = self.read_mtp_round(sampler, top_k, n);
                            for &t in &d_toks {
                                check_greedy_token(t)?;
                            }
                            pending_drafts = Some(PendingDrafts {
                                tokens: d_toks,
                                dists: d_dists,
                                is_mtp: true,
                                pre_verified: false,
                            });
                        }
                    } else if !ng_cpu.is_empty() {
                        pending_drafts = Some(PendingDrafts {
                            tokens: ng_cpu,
                            dists: Vec::new(),
                            is_mtp: false,
                            pre_verified: fused,
                        });
                    }
                    continue;
                }
                if accepted < draft_count {
                    // The verify round left `state`/`history` at the pre-verify boundary and only
                    // wrote `rollback_*`. Replaying the accepted prefix here keeps the GDN state
                    // consistent with `position` when generation exits early (EOS/stop/max tokens);
                    // without it a reused engine that prefix-caches these tokens would skip
                    // prefill over tokens the recurrent state never consumed. Same ops and
                    // buffer-handle swap as the continue path above.
                    let kept_u32 = kept_len as u32;
                    let mut batch = CommandBatch::new_concurrent(&self.ctx)?;
                    for rstate in &self.recurrent {
                        self.ops.gdn_replay_state_only(
                            &mut batch,
                            &rstate.tape_qkv,
                            &rstate.tape_convolved,
                            &rstate.tape_decay,
                            &rstate.tape_beta,
                            &rstate.history,
                            &rstate.rollback_history,
                            &rstate.state,
                            &rstate.rollback_state,
                            kept_u32,
                        );
                    }
                    for pass in &self.lt2_recurrent[..active_extra] {
                        for rstate in pass {
                            self.ops.gdn_replay_state_only(
                                &mut batch,
                                &rstate.tape_qkv,
                                &rstate.tape_convolved,
                                &rstate.tape_decay,
                                &rstate.tape_beta,
                                &rstate.history,
                                &rstate.rollback_history,
                                &rstate.state,
                                &rstate.rollback_state,
                                kept_u32,
                            );
                        }
                    }
                    for rstate in &mut self.recurrent {
                        std::mem::swap(&mut rstate.state, &mut rstate.rollback_state);
                        std::mem::swap(&mut rstate.history, &mut rstate.rollback_history);
                    }
                    for pass in &mut self.lt2_recurrent[..active_extra] {
                        for rstate in pass {
                            std::mem::swap(&mut rstate.state, &mut rstate.rollback_state);
                            std::mem::swap(&mut rstate.history, &mut rstate.rollback_history);
                        }
                    }
                    batch.commit_and_await().await?;
                }
                // Keep position consistent with the tokens committed to `generated` even when
                // ending here on EOS/should_stop or context-full.
                self.position += kept_len;
                break;
            }

            let top_k = sampler.active_top_k();
            self.build_dry_penalties(&history, &[anchor], !closed_thinking, prompt_len);
            if !closed_thinking {
                if generated.len() >= LOOP_THINK_FLOOR && self.dry_scratch_has_loop() {
                    loop_hits += 1;
                    if loop_hits >= LOOP_CONFIRM_HITS && loop_triggered_at.is_none() {
                        loop_triggered_at = Some(generated.len());
                    }
                }
                let close_floor = loop_triggered_at;
                if let Some(floor) = close_floor {
                    self.push_think_end_boost(0, anchor, generated.len(), floor);
                }
            }
            self.forward_step_async(
                Some(&[anchor]),
                1,
                Rope::Text(self.rope_delta),
                false,
                1,
                top_k,
            )
            .await?;
            self.position += 1;
            let next_id = if top_k == 1 {
                check_greedy_token(self.sampling.read_greedy_row0().best_id)?
            } else {
                self.sample_row(sampler, 0, None).0
            };
            let next_id = check_greedy_token(next_id)?;
            let next_is_eos = sampler.is_eos(next_id);
            generated.push(next_id);
            history.push(next_id);
            self.record_recent_token(next_id, 1);
            if next_is_eos {
                break;
            }
            if let Some(piece) = self.stream_token_piece(&mut stream_state, next_id) {
                on_piece(&piece);
                if should_stop() {
                    break;
                }
            }
        }

        if let Some(piece) = Self::flush_stream_state(&mut stream_state) {
            on_piece(&piece);
        }

        self.active_tokens = history[..self.position.min(history.len())].to_vec();
        let decode_ms = t_decode_start.elapsed().as_secs_f64() * 1000.0;
        let decode_tokens = generated.len().saturating_sub(1);
        let (reasoning_text, text) = self.split_reasoning_and_text(&generated)?;
        Ok(GenerationReport {
            text,
            reasoning_text,
            prompt_tokens: prompt_ids.len(),
            cached_prefix_tokens,
            generated_tokens: generated.len(),
            #[cfg(test)]
            token_ids: generated,
            prefill_ms,
            decode_ms,
            prefill_tok_per_s: (prompt_ids.len() as f64) / (prefill_ms / 1000.0).max(1e-6),
            decode_tok_per_s: if decode_ms > 0.0 {
                (decode_tokens as f64) / (decode_ms / 1000.0)
            } else {
                0.0
            },
            speculative_rounds,
            drafted_tokens,
            accepted_tokens,
            ngram_accepted_tokens,
            decode_encode_ms: self.last_encode_ms + self.last_cpu_ms,
            decode_cpu_ms: self.last_cpu_ms,
            decode_dispatches: self.last_dispatches,
        })
    }

    #[expect(unsafe_code)]
    pub(super) async fn generate_multimodal_streaming_async_stoppable(
        &mut self,
        image_bytes: &[u8],
        prompt: &str,
        params: SamplingParams,
        mut on_piece: impl FnMut(&str),
        mut should_stop: impl FnMut() -> bool,
    ) -> crate::Result<GenerationReport> {
        let owned_bytes = image_bytes.to_vec();
        let prep =
            tokio::task::spawn_blocking(move || PreparedImage::from_bytes(&owned_bytes, 1280))
                .await
                .map_err(|e| Error::InvalidArgument(format!("image prep join failed: {e}")))??;
        self.ensure_vision_tower()?;
        let encoded = {
            let vis = self
                .vision
                .as_mut()
                .ok_or_else(|| Error::InvalidArgument("vision tower not loaded".into()))?;
            vis.encode(&self.ctx, &prep)?
        };
        self.vision = None;

        let images = [encoded];
        let (prompt_ids, pos3d, rope_delta) = self.build_multimodal_prompt(&images, prompt)?;
        let flat_img_embeds = &images[0].embeddings;
        self.reset();
        self.rope_delta = rope_delta;

        let t_prefill_start = Instant::now();
        let mut img_feat_cursor = 0_usize;
        let mut start = 0;
        let mut sampler = Sampler::new(params);
        while start < prompt_ids.len() {
            if should_stop() {
                self.active_tokens.clear();
                self.rope_delta = 0;
                self.position = 0;
                let generated: Vec<u32> = Vec::new();
                let (reasoning_text, text) = self.split_reasoning_and_text(&generated)?;
                let prefill_ms = t_prefill_start.elapsed().as_secs_f64() * 1000.0;
                return Ok(GenerationReport {
                    text,
                    reasoning_text,
                    prompt_tokens: prompt_ids.len(),
                    cached_prefix_tokens: 0,
                    generated_tokens: 0,
                    #[cfg(test)]
                    token_ids: generated,
                    prefill_ms,
                    decode_ms: 0.0,
                    prefill_tok_per_s: (prompt_ids.len() as f64) / (prefill_ms / 1000.0).max(1e-6),
                    decode_tok_per_s: 0.0,
                    speculative_rounds: 0,
                    drafted_tokens: 0,
                    accepted_tokens: 0,
                    ngram_accepted_tokens: 0,
                    decode_encode_ms: 0.0,
                    decode_cpu_ms: 0.0,
                    decode_dispatches: 0,
                });
            }
            let end = (start + self.profile.prefill_rows).min(prompt_ids.len());
            let chunk = &prompt_ids[start..end];
            let is_last = end == prompt_ids.len();
            self.embed_tokens_into_hidden_async(chunk).await?;
            unsafe {
                let h_slice = &mut self.hidden.as_mut_slice::<f32>()[..chunk.len() * WIDTH];
                for (t, &id) in chunk.iter().enumerate() {
                    if id == IMAGE_TOKEN_ID && img_feat_cursor + WIDTH <= flat_img_embeds.len() {
                        h_slice[t * WIDTH..(t + 1) * WIDTH].copy_from_slice(
                            &flat_img_embeds[img_feat_cursor..img_feat_cursor + WIDTH],
                        );
                        img_feat_cursor += WIDTH;
                    }
                }
                let r_slice = &mut self.rope_rows_buf.as_mut_slice::<[u32; 4]>()[..chunk.len()];
                r_slice.copy_from_slice(&pos3d[start..end]);
            }
            let rope_buf = self.rope_rows_buf.clone();
            self.dry_scratch.clear();
            self.forward_step_async(
                None,
                chunk.len(),
                Rope::Canvas(&rope_buf, 0),
                false,
                usize::from(is_last),
                if is_last { sampler.active_top_k() } else { 0 },
            )
            .await?;
            self.position += chunk.len();
            start = end;
        }
        let report = self
            .decode_from_prefilled_logits_async_stoppable(
                &prompt_ids,
                0,
                t_prefill_start.elapsed().as_secs_f64() * 1000.0,
                None,
                &mut sampler,
                &mut on_piece,
                &mut should_stop,
            )
            .await;
        self.active_tokens.clear();
        self.rope_delta = 0;
        self.position = 0;
        report
    }
}
