use super::{
    ANE_MIN_ROWS, EncodedImage, Error, GenerationReport, GreedyRowResult, IM_END_ID,
    IMAGE_TOKEN_ID, Instant, LoraAdapter, MAX_VERIFY_TOKENS, NEWLINE_ID, YowieEngine, PreparedImage,
    Sampler, SamplingParams, THINK_END_ID, VISION_END_ID, VISION_START_ID, VisionAneOffload,
    VisionAneState, VisionEncoder, block_on_future, compute_mrope_positions,
    detect_degenerate_cycle,
};

impl YowieEngine {
    /// Generate a completion from `prompt_ids` with adaptive N-gram prompt-lookup speculation.
    pub fn generate_ids(
        &mut self,
        prompt_ids: &[u32],
        params: SamplingParams,
    ) -> crate::Result<GenerationReport> {
        self.generate_ids_streaming(prompt_ids, params, |_| {})
    }
    /// Read sampled row `row` of the batch: greedy rows when `greedy_rows` is `Some` (its `row`
    /// entry), else the row's top-k candidates through `sampler`. Returns the pick and the step's
    /// RPDI entropy, `exp(-margin / 2)` from the top-2 logit margin (4.0 when unknown).
    pub(super) fn sample_row(
        &self,
        sampler: &mut Sampler,
        row: usize,
        greedy_rows: Option<&[GreedyRowResult]>,
    ) -> (u32, f32) {
        greedy_rows.map_or_else(
            || {
                let cands = self.sampling.read_topk_row(row, sampler.active_top_k());
                let margin = if cands.len() >= 2 {
                    (cands[0].logit - cands[1].logit).max(0.0)
                } else {
                    4.0
                };
                (
                    sampler.select_from_candidates(cands).token_id,
                    (-0.5 * margin).exp(),
                )
            },
            |rows| {
                let r = &rows[row];
                let margin = (r.best_logit - r.second_logit).max(0.0);
                (r.best_id, (-0.5 * margin).exp())
            },
        )
    }

    /// Whether the DRY scratch shows a heavy repeating n-gram (weight >= 32) or verbatim loop.
    #[must_use]
    pub(super) fn dry_scratch_has_loop(&self) -> bool {
        self.dry_scratch
            .iter()
            .any(|&[t, w]| (t >> 24) < 0x80 && w >= 32)
    }

    /// Push the dynamic think-end boost only as a late safety net after `think_floor` tokens when
    /// a genuine verbatim cycle is reached inside `<think>`. Line-break
    /// tokens triple the boost.
    pub(super) fn push_think_end_boost(
        &mut self,
        row: u32,
        prev_tok: u32,
        generated_len: usize,
        think_floor: usize,
    ) {
        if self.dry_scratch.len() >= 4096 {
            return;
        }
        let excess = generated_len.saturating_sub(think_floor);
        // Only close `</think>` on newline/paragraph boundaries (`\n`, `\n\n`, `.\n\n`, `.\n`) —
        // never on bare `.` (token 13), which splits decimal numbers (`4.1357`) and Rust method calls.
        let at_boundary = matches!(prev_tok, 198 | 271 | 382 | 624);
        // Prefer closing `</think>` on a line boundary so code blocks and formulas are
        // never split mid-token; fall back to an unconditional boost only past 64 tokens of excess.
        if !at_boundary && excess < 64 {
            return;
        }
        let base_boost = (120 + excess * 8).min(500) as u32;
        let mult = if at_boundary || excess >= 80 { 3 } else { 1 };
        let cap = if excess >= 80 { 900 } else { 500 };
        let tagged = (0x80_u32 | row) << 24 | THINK_END_ID;
        self.dry_scratch
            .push([tagged, (base_boost * mult).min(cap)]);
    }

    pub(super) fn record_recent_token(&mut self, token_id: u32, weight: u32) {
        // Counts are only consumed while a penalty is active (`build_dry_penalties` gate),
        // and every activation site clears the list first, so tracking while inactive is waste.
        if (self.rep_penalty - 1.0).abs() <= 1e-4 && self.presence_penalty.abs() <= 1e-4 {
            return;
        }
        let tagged = 0xFF00_0000 | (token_id & 0x00FF_FFFF);
        if let Some(entry) = self
            .recent_token_counts
            .iter_mut()
            .find(|pair| pair[0] == tagged)
        {
            entry[1] = entry[1].saturating_add(weight);
        } else if self.recent_token_counts.len() >= 2048 {
            self.recent_token_counts.remove(0);
            self.recent_token_counts.push([tagged, weight]);
        } else {
            self.recent_token_counts.push([tagged, weight]);
        }
    }

    /// Build `dry_scratch` combining global `recent_token_counts` (`0xFF` row mask) with, when
    /// `ngrams` (reasoning still open), exact per-row DRY (Don't Repeat Yourself) exponential
    /// n-gram penalties for each row `r` of `block`. Answers, code and tool calls must copy
    /// identifiers verbatim, so they never get DRY. For row `r`, the context ends with `history` +
    /// `block[1..=r]`; any earlier match of length `L >= 3` in the last 512 tokens penalizes it.
    pub(crate) fn build_dry_penalties(
        &mut self,
        history: &[u32],
        block: &[u32],
        ngrams: bool,
        min_pos: usize,
    ) {
        let t_cpu = Instant::now();
        self.dry_scratch.clear();
        if (self.rep_penalty - 1.0).abs() > 1e-4 || self.presence_penalty.abs() > 1e-4 {
            self.dry_scratch
                .extend_from_slice(&self.recent_token_counts);
        }
        let hist_len = history.len();
        let search_start = hist_len.saturating_sub(512).max(min_pos);
        if !ngrams {
            // Answers, code and tool calls never get DRY (identifiers must copy verbatim), but a
            // degenerate verbatim cycle is not legitimate repetition: penalize the token that
            // would extend the loop, growing with how many times it has already repeated. The
            // cycle is already established in `history`, so the detection runs once and the
            // penalty applies to every verify row (each row's context ends inside the same loop).
            if let Some((period, cycles)) = detect_degenerate_cycle(history)
                && cycles >= 4
            {
                let continuation = history[history.len() - period];
                let excess = (cycles - 4).min(7);
                let weight = (32_u32 << excess).min(500);
                for row_idx in 0..block.len().min(MAX_VERIFY_TOKENS) {
                    if self.dry_scratch.len() >= 1024 {
                        break;
                    }
                    let tagged = ((row_idx as u32) << 24) | (continuation & 0x00FF_FFFF);
                    self.dry_scratch.push([tagged, weight]);
                }
            }
            self.last_cpu_ms = t_cpu.elapsed().as_secs_f64().mul_add(1e3, self.last_cpu_ms);
            return;
        }
        if hist_len < search_start + 4 {
            return;
        }
        for row_idx in 0..block.len().min(MAX_VERIFY_TOKENS) {
            let extra = &block[1..=row_idx];
            let total_len = hist_len + extra.len();
            let token_at = |idx: usize| -> u32 {
                if idx < hist_len {
                    history[idx]
                } else {
                    extra[idx - hist_len]
                }
            };
            let last_tok = token_at(total_len - 1);
            let prev_tok = token_at(total_len - 2);
            let mut max_match_per_tok: Vec<(u32, usize)> = Vec::new();
            for end_pos in (search_start + 3..total_len - 1).rev() {
                if token_at(end_pos - 1) == last_tok
                    && token_at(end_pos - 2) == prev_tok
                    && token_at(end_pos - 3) == token_at(total_len - 3)
                {
                    let mut match_len = 3_usize;
                    while match_len < 16
                        && end_pos > match_len
                        && total_len > match_len
                        && token_at(end_pos - 1 - match_len) == token_at(total_len - 1 - match_len)
                    {
                        match_len += 1;
                    }
                    let cand = token_at(end_pos);
                    if let Some(existing) = max_match_per_tok.iter_mut().find(|p| p.0 == cand) {
                        existing.1 = existing.1.max(match_len);
                    } else if max_match_per_tok.len() < 16 {
                        max_match_per_tok.push((cand, match_len));
                    }
                }
            }
            for (cand, match_len) in max_match_per_tok {
                // Only penalize long (>= 6-token) repeats inside `<think>` so normal math steps,
                // variable names, and structured checklists never get corrupted.
                if match_len < 6 {
                    continue;
                }
                let exp_shift = (match_len.saturating_sub(6)).min(7);
                let weight = (8_u32 << exp_shift).min(500);
                let tagged = ((row_idx as u32) << 24) | (cand & 0x00FF_FFFF);
                if self.dry_scratch.len() < 4096 {
                    self.dry_scratch.push([tagged, weight]);
                }
            }
        }
        if let Some((period, cycles)) = detect_degenerate_cycle(history)
            && cycles >= 8
        {
            let continuation = history[history.len() - period];
            let excess = (cycles - 8).min(7);
            let weight = (32_u32 << excess).min(500);
            for row_idx in 0..block.len().min(MAX_VERIFY_TOKENS) {
                if self.dry_scratch.len() >= 4096 {
                    break;
                }
                let tagged = ((row_idx as u32) << 24) | (continuation & 0x00FF_FFFF);
                self.dry_scratch.push([tagged, weight]);
            }
        }
        self.last_cpu_ms = t_cpu.elapsed().as_secs_f64().mul_add(1e3, self.last_cpu_ms);
    }
    /// Checkpoint boundaries to stop prefill at: the longest resident-prefix LCP, the system
    /// turn's end (agents resend it), and — for short prompts — the final row. Each is `(row,
    /// pinned)`; `pinned` checkpoints survive eviction.
    pub(super) fn prefill_milestones(&self, prompt_ids: &[u32]) -> Vec<(usize, bool)> {
        let mut milestones = Vec::with_capacity(3);
        let lcp_with_resident = self
            .active_tokens
            .iter()
            .zip(prompt_ids)
            .take_while(|(a, b)| a == b)
            .count()
            .min(prompt_ids.len().saturating_sub(1));
        if lcp_with_resident >= 8 && lcp_with_resident < prompt_ids.len() {
            milestones.push((lcp_with_resident, true));
        }
        // The first turn's end (the system prompt, however long) is the prefix agents resend.
        if let Some(pos) = prompt_ids.iter().position(|&id| id == IM_END_ID) {
            let se = if prompt_ids.get(pos + 1) == Some(&NEWLINE_ID) {
                pos + 2
            } else {
                pos + 1
            };
            if se >= 8 && se < prompt_ids.len() {
                milestones.push((se, true));
            }
        }
        if prompt_ids.len() >= 32 && prompt_ids.len() <= ANE_MIN_ROWS {
            milestones.push((prompt_ids.len() - 1, false));
        }
        milestones.sort_by_key(|&(pos, _)| pos);
        milestones.dedup_by_key(|m| m.0);
        milestones
    }

    pub fn generate_ids_streaming(
        &mut self,
        prompt_ids: &[u32],
        params: SamplingParams,
        on_piece: impl FnMut(&str),
    ) -> crate::Result<GenerationReport> {
        let mut on_piece = Some(on_piece);
        block_on_future(self.generate_ids_streaming_async_stoppable(
            prompt_ids,
            params,
            |piece| {
                if let Some(f) = &mut on_piece {
                    f(piece);
                }
            },
            || false,
        ))
    }

    /// Generate a multimodal response from an image (`image_bytes`) + text prompt (`prompt`),
    /// automatically lazy-loading `Region "vision"` (Yowie-2B 24L `ViT` + MGVB `≤ 512` tokens)
    /// and evicting it before text decode when `keep_vision == false`.
    pub fn generate_multimodal(
        &mut self,
        image_bytes: &[u8],
        prompt: &str,
        params: SamplingParams,
    ) -> crate::Result<GenerationReport> {
        self.generate_multimodal_streaming(image_bytes, prompt, params, |_| {})
    }

    pub fn generate_multimodal_streaming(
        &mut self,
        image_bytes: &[u8],
        prompt: &str,
        params: SamplingParams,
        on_piece: impl FnMut(&str),
    ) -> crate::Result<GenerationReport> {
        let mut on_piece = Some(on_piece);
        let report = block_on_future(self.generate_multimodal_streaming_async_stoppable(
            image_bytes,
            prompt,
            params,
            |piece| {
                if let Some(f) = &mut on_piece {
                    f(piece);
                }
            },
            || false,
        ))?;
        self.active_tokens.clear();
        self.rope_delta = 0;
        self.position = 0;
        Ok(report)
    }

    /// Build the multimodal token sequence for `images` + `prompt` using `Yowie-2B`'s
    /// `<|vision_start|><|image_pad|>...<|vision_end|>` layout and 3D M-RoPE positions.
    pub(super) fn build_multimodal_prompt(
        &self,
        images: &[EncodedImage],
        prompt: &str,
    ) -> crate::Result<(Vec<u32>, Vec<[u32; 4]>, i32)> {
        const USER_MARKER: &str = "<|im_start|>user\n";
        let prompt_ids = if let Some(marker_pos) = prompt.rfind(USER_MARKER) {
            // Preformatted conversation (e.g. from the HTTP server): encode up to and including
            // the final user marker, splice in the vision blocks, then encode the tail.
            let head_end = marker_pos + USER_MARKER.len();
            let (head, tail) = prompt.split_at_checked(head_end).ok_or_else(|| {
                Error::InvalidArgument("user marker boundary is not a char boundary".into())
            })?;
            let mut ids = self.encode_text(head)?;
            for img in images {
                ids.push(VISION_START_ID);
                ids.extend(std::iter::repeat_n(IMAGE_TOKEN_ID, img.token_count));
                ids.push(VISION_END_ID);
            }
            ids.extend(self.encode_text(tail)?);
            ids
        } else {
            let mut ids = self.encode_text(&format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n",
                Self::DEFAULT_SYSTEM_PROMPT
            ))?;
            for img in images {
                ids.push(VISION_START_ID);
                ids.extend(std::iter::repeat_n(IMAGE_TOKEN_ID, img.token_count));
                ids.push(VISION_END_ID);
            }
            let suffix = format!("{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n");
            ids.extend(self.encode_text(&suffix)?);
            ids
        };

        let (flat_pos, rope_delta) = compute_mrope_positions(&prompt_ids, images);
        let pos3d: Vec<[u32; 4]> = flat_pos.as_chunks::<4>().0.to_vec();
        Ok((prompt_ids, pos3d, rope_delta))
    }

    /// Lazily map `Region "vision"` from `self.model_path` only when visual input arrives.
    pub(super) fn ensure_vision_tower(&mut self) -> crate::Result<()> {
        if self.vision.is_some() {
            return Ok(());
        }
        if self.has_vision_region {
            self.vision = Some(VisionEncoder::open_region(
                &self.ctx,
                &self.shaders,
                &self.model_path,
            )?);
            return Ok(());
        }
        Err(Error::InvalidArgument(
            "this artifact does not include a \"vision\" region".into(),
        ))
    }

    /// Lazily map `Region "aux"` (System One `LoRA`, `DecisionHead`, `EmbeddingHead`) on first use.
    pub(super) fn ensure_aux_region(&mut self) -> crate::Result<()> {
        if self.aux.is_some() {
            return Ok(());
        }
        if self.has_aux_region {
            self.aux = Some(LoraAdapter::open_aux_region(&self.ctx, &self.model_path)?);
        }
        Ok(())
    }

    /// Encode already-prepared images (async entry points decode on the blocking pool
    /// first). Evicting the vision tower afterwards is the caller's job.
    pub(super) fn encode_images_inner(
        &mut self,
        prepared: &[PreparedImage],
    ) -> crate::Result<Vec<EncodedImage>> {
        if prepared.is_empty() {
            return Ok(Vec::new());
        }
        self.ensure_vision_tower()?;
        if self.vision_ane.is_none() {
            self.vision_ane = Some(VisionAneState::start());
        }
        // Non-blocking poll: a still-compiling program just means GPU encode for this call.
        if matches!(self.vision_ane, Some(VisionAneState::Pending(_))) {
            let state = self.vision_ane.take();
            if let Some(VisionAneState::Pending(rx)) = state {
                self.vision_ane = Some(match rx.try_recv() {
                    Ok(Ok(prog)) => match VisionAneOffload::new(&self.ctx, &self.shaders, &prog) {
                        Ok(offload) => VisionAneState::Ready(Box::new(offload)),
                        Err(e) => VisionAneState::Off(e.to_string()),
                    },
                    Ok(Err(e)) => VisionAneState::Off(e.to_string()),
                    Err(std::sync::mpsc::TryRecvError::Empty) => VisionAneState::Pending(rx),
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        VisionAneState::Off("vision ANE compile thread disconnected".into())
                    }
                });
            }
        }
        let mut encoded = Vec::with_capacity(prepared.len());
        {
            let vis = self
                .vision
                .as_mut()
                .ok_or_else(|| Error::InvalidArgument("vision tower not loaded".into()))?;
            let offload = match &self.vision_ane {
                Some(VisionAneState::Ready(off))
                    if !matches!(self.vision_ane_decision, Some(Err(_))) =>
                {
                    Some(off.as_ref())
                }
                _ => None,
            };
            let mut calibrated = self.vision_ane_decision.is_some();
            for img in prepared {
                if !calibrated && let Some(off) = offload {
                    let calib_tokens = (img.num_patches() as u32).clamp(64, 1024);
                    self.vision_ane_decision =
                        Some(vis.calibrate_ane(&self.ctx, off, calib_tokens)?);
                    calibrated = true;
                }
                let active_ane =
                    offload.filter(|_| matches!(self.vision_ane_decision, Some(Ok(_))));
                encoded.push(vis.encode_with_ane(&self.ctx, img, active_ane)?);
            }
        }
        Ok(encoded)
    }

    /// Decode+patchify images on the blocking pool; async entry points call this so
    /// image CPU work never parks the engine worker thread.
    pub(super) async fn prepare_images_async(
        images: Vec<Vec<u8>>,
    ) -> crate::Result<Vec<PreparedImage>> {
        tokio::task::spawn_blocking(move || {
            images
                .iter()
                .map(|raw| PreparedImage::from_bytes(raw, 1280))
                .collect()
        })
        .await
        .map_err(|e| Error::InvalidArgument(format!("image prep join failed: {e}")))?
    }
}
