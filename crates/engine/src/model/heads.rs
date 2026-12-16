use super::{
    BTreeMap, CommandBatch, EOS_TOKEN_ID, EPSILON, Error, IMAGE_TOKEN_ID, Instant, YowieEngine,
    Rope, SYSTEM_ONE_LM_HEAD_MAX_OPTIONS, SystemOneAnswer, SystemOneRequest, SystemOneResponse,
    SystemOneUsage, VISION_END_ID, VISION_START_ID, VOCAB, WIDTH, block_on_future, build_answer,
    compute_mrope_positions, prepare_request, render_systemone_lm_head,
    render_systemone_visible_v1, softmax_logits,
};

impl YowieEngine {
    /// Evaluate a `TypeSafe` System One request (`noul` / `choice` / `score`) in one prefill pass
    /// per question (`0` generated tokens), using native `lm_head` option-logit readout (with an
    /// optional swappable System One `LoRA` in `Region "aux"`), or `DecisionHead` when packed.
    pub fn system_one(&mut self, req: &SystemOneRequest) -> crate::Result<SystemOneResponse> {
        block_on_future(self.system_one_async(req.clone()))
    }

    /// Async twin of `system_one`: image decode runs on the blocking pool and every
    /// GPU step is awaited instead of waited on.
    #[expect(unsafe_code)]
    pub async fn system_one_async(
        &mut self,
        mut req: SystemOneRequest,
    ) -> crate::Result<SystemOneResponse> {
        let t0 = Instant::now();
        let (state_text, questions) = prepare_request(&req)?;
        let prepared = Self::prepare_images_async(std::mem::take(&mut req.images)).await?;
        let encoded_images = self.encode_images_inner(&prepared)?;
        self.vision = None;

        // Lazily load Region "aux" if present (optional swappable System One `LoRA` / `DecisionHead`).
        self.ensure_aux_region()?;
        let (decision_head, has_s1_lora) = self.aux.as_ref().map_or((None, false), |aux| {
            (aux.decision_head.clone(), aux.has_lora)
        });

        let saved_loop_depth = self.loop_depth;
        self.loop_depth = 1; // System One uses a single causal prefill pass
        self.lora_active = has_s1_lora;

        let result = async {
            let mut answers: BTreeMap<String, SystemOneAnswer> = BTreeMap::new();
            let mut total_input_tokens = 0_usize;
            let mut used_decision_head = false;

            let flat_embeds: Vec<f32> = encoded_images
                .iter()
                .flat_map(|im| im.embeddings.iter().copied())
                .collect();

            for q in &questions {
                let use_dh =
                    decision_head.is_some() && q.options.len() > SYSTEM_ONE_LM_HEAD_MAX_OPTIONS;

                if !use_dh && q.options.len() > SYSTEM_ONE_LM_HEAD_MAX_OPTIONS {
                    return Err(Error::InvalidArgument(format!(
                        "question '{}' has {} options (> {SYSTEM_ONE_LM_HEAD_MAX_OPTIONS}) and no DecisionHead is packed in Region \"aux\"",
                        q.id,
                        q.options.len()
                    )));
                }

                let mut ids = self.encode_text("<|im_start|>user\n")?;
                for img in &encoded_images {
                    ids.push(VISION_START_ID);
                    ids.extend(std::iter::repeat_n(IMAGE_TOKEN_ID, img.token_count));
                    ids.push(VISION_END_ID);
                }

                let option_token_ids = if use_dh {
                    used_decision_head = true;
                    let prompt_text = render_systemone_visible_v1(&state_text, q);
                    ids.extend(self.encode_text(&format!("{prompt_text}<|im_end|>\n"))?);
                    // Trailing soft J-slot position (embedding replaced with `head.decision_slot`).
                    ids.push(EOS_TOKEN_ID);
                    Vec::new()
                } else {
                    let (prompt_text, option_labels) = render_systemone_lm_head(&state_text, q)?;
                    ids.extend(self.encode_text(&format!(
                        "{prompt_text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
                    ))?);
                    let mut tok_ids = Vec::with_capacity(option_labels.len());
                    for lbl in &option_labels {
                        let enc = self.encode_text(lbl)?;
                        let tok_id = *enc.first().ok_or_else(|| {
                            Error::Tokenizer(format!("empty tokenization for option label {lbl:?}"))
                        })?;
                        tok_ids.push(tok_id as usize);
                    }
                    tok_ids
                };
                total_input_tokens += ids.len();

                let (flat_pos, _) = compute_mrope_positions(&ids, &encoded_images);
                let pos3d: Vec<[u32; 4]> = flat_pos.as_chunks::<4>().0.to_vec();

                self.reset();
                let mut img_cursor = 0_usize;
                let mut start = 0_usize;
                let total_len = ids.len();
                while start < total_len {
                    let end = (start + self.profile.prefill_rows).min(total_len);
                    let chunk = &ids[start..end];
                    let is_last = end == total_len;
                    self.embed_tokens_into_hidden_async(chunk).await?;
                    unsafe {
                        let h_slice = &mut self.hidden.as_mut_slice::<f32>()[..chunk.len() * WIDTH];
                        if !encoded_images.is_empty() {
                            for (t, &id) in chunk.iter().enumerate() {
                                if id == IMAGE_TOKEN_ID && img_cursor + WIDTH <= flat_embeds.len() {
                                    h_slice[t * WIDTH..(t + 1) * WIDTH].copy_from_slice(
                                        &flat_embeds[img_cursor..img_cursor + WIDTH],
                                    );
                                    img_cursor += WIDTH;
                                }
                            }
                        }
                        if use_dh
                            && is_last
                            && let Some(head) = decision_head.as_ref()
                        {
                            let last_off = (chunk.len() - 1) * WIDTH;
                            h_slice[last_off..last_off + WIDTH]
                                .copy_from_slice(&head.decision_slot);
                        }
                        if !encoded_images.is_empty() {
                            let r_slice =
                                &mut self.rope_rows_buf.as_mut_slice::<[u32; 4]>()[..chunk.len()];
                            r_slice.copy_from_slice(&pos3d[start..end]);
                        }
                    }
                    let rope_buf = self.rope_rows_buf.clone();
                    let rope = if encoded_images.is_empty() {
                        Rope::Text(0)
                    } else {
                        Rope::Canvas(&rope_buf, 0)
                    };
                    let compute_logits_rows = usize::from(!use_dh && is_last);
                    self.forward_step_async(None, chunk.len(), rope, false, compute_logits_rows, 0)
                        .await?;
                    self.position += chunk.len();
                    start = end;
                }

                let probs = if use_dh {
                    let head = decision_head
                        .as_ref()
                        .ok_or_else(|| Error::InvalidArgument("missing DecisionHead".into()))?;
                    let last_chunk_len = (total_len - 1) % self.profile.prefill_rows + 1;
                    let last_row_off = (last_chunk_len - 1) * WIDTH * 4;
                    let payload = self.artifact.payload_buffer.clone();
                    let mut norm_batch = CommandBatch::new(&self.ctx)?;
                    self.ops.rms_norm_at(
                        &mut norm_batch,
                        &self.hidden,
                        last_row_off,
                        &payload,
                        self.final_norm,
                        &self.normed,
                        WIDTH as u32,
                        1,
                        EPSILON,
                    );
                    norm_batch.commit_and_await().await?;
                    let h_j = unsafe { &self.normed.as_slice::<f32>()[..WIDTH] };
                    head.probabilities(h_j, q.options.len())
                } else {
                    let logits_row = unsafe { &self.logits.as_slice::<f32>()[..VOCAB] };
                    let opt_logits: Vec<f32> = option_token_ids
                        .iter()
                        .map(|&tid| logits_row.get(tid).copied().unwrap_or(f32::NEG_INFINITY))
                        .collect();
                    softmax_logits(&opt_logits)
                };
                answers.insert(q.id.clone(), build_answer(q, &probs));
            }

            let mode = match (used_decision_head, has_s1_lora) {
                (true, true) => "decision_head_lora",
                (true, false) => "decision_head",
                (false, true) => "lm_head_lora",
                (false, false) => "lm_head",
            };
            Ok(SystemOneResponse {
                model: req.model.clone(),
                answers,
                usage: SystemOneUsage {
                    input_tokens: total_input_tokens,
                    output_tokens: 0,
                },
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                mode: mode.into(),
            })
        }
        .await;

        self.lora_active = false;
        self.loop_depth = saved_loop_depth;
        self.reset();
        result
    }

    /// Compute an L2-normalized Matryoshka (`64..=2048d`) multimodal embedding from text and/or
    /// images, using `EmbeddingHead` in `Region "aux"` when packed or the final-RMSNorm last-token
    /// representation natively.
    pub fn embed(&mut self, text: &str, images: &[Vec<u8>], dim: usize) -> crate::Result<Vec<f32>> {
        block_on_future(self.embed_async(text.to_owned(), images.to_vec(), dim))
    }

    /// Async twin of `embed`: image decode runs on the blocking pool and every GPU
    /// step is awaited instead of waited on.
    #[expect(unsafe_code)]
    pub async fn embed_async(
        &mut self,
        text: String,
        images: Vec<Vec<u8>>,
        dim: usize,
    ) -> crate::Result<Vec<f32>> {
        let prepared = Self::prepare_images_async(images).await?;
        let encoded_images = self.encode_images_inner(&prepared)?;
        self.vision = None;
        self.ensure_aux_region()?;
        let head = self.aux.as_ref().and_then(|a| a.embedding_head.clone());

        let saved_loop_depth = self.loop_depth;
        self.loop_depth = 1;
        self.lora_active = false;

        let result = async {
            let mut ids = self.encode_text("<|im_start|>user\n")?;
            for img in &encoded_images {
                ids.push(VISION_START_ID);
                ids.extend(std::iter::repeat_n(IMAGE_TOKEN_ID, img.token_count));
                ids.push(VISION_END_ID);
            }
            ids.extend(self.encode_text(&format!("{text}<|im_end|>\n"))?);
            if head.is_some() {
                ids.push(EOS_TOKEN_ID);
            }

            let flat_embeds: Vec<f32> = encoded_images
                .iter()
                .flat_map(|im| im.embeddings.iter().copied())
                .collect();
            let (flat_pos, _) = compute_mrope_positions(&ids, &encoded_images);
            let pos3d: Vec<[u32; 4]> = flat_pos.as_chunks::<4>().0.to_vec();

            self.reset();
            let mut img_cursor = 0_usize;
            let mut start = 0_usize;
            let total_len = ids.len();
            while start < total_len {
                let end = (start + self.profile.prefill_rows).min(total_len);
                let chunk = &ids[start..end];
                let is_last = end == total_len;
                self.embed_tokens_into_hidden_async(chunk).await?;
                unsafe {
                    let h_slice = &mut self.hidden.as_mut_slice::<f32>()[..chunk.len() * WIDTH];
                    if !encoded_images.is_empty() {
                        for (t, &id) in chunk.iter().enumerate() {
                            if id == IMAGE_TOKEN_ID && img_cursor + WIDTH <= flat_embeds.len() {
                                h_slice[t * WIDTH..(t + 1) * WIDTH]
                                    .copy_from_slice(&flat_embeds[img_cursor..img_cursor + WIDTH]);
                                img_cursor += WIDTH;
                            }
                        }
                    }
                    if is_last && let Some(h) = head.as_ref() {
                        let last_off = (chunk.len() - 1) * WIDTH;
                        h_slice[last_off..last_off + WIDTH].copy_from_slice(&h.embedding_slot);
                    }
                    if !encoded_images.is_empty() {
                        let r_slice =
                            &mut self.rope_rows_buf.as_mut_slice::<[u32; 4]>()[..chunk.len()];
                        r_slice.copy_from_slice(&pos3d[start..end]);
                    }
                }
                let rope_buf = self.rope_rows_buf.clone();
                let rope = if encoded_images.is_empty() {
                    Rope::Text(0)
                } else {
                    Rope::Canvas(&rope_buf, 0)
                };
                self.forward_step_async(None, chunk.len(), rope, false, 0, 0)
                    .await?;
                self.position += chunk.len();
                start = end;
            }

            let last_chunk_len = (total_len - 1) % self.profile.prefill_rows + 1;
            let last_row_off = (last_chunk_len - 1) * WIDTH * 4;
            let payload = self.artifact.payload_buffer.clone();
            let mut norm_batch = CommandBatch::new(&self.ctx)?;
            self.ops.rms_norm_at(
                &mut norm_batch,
                &self.hidden,
                last_row_off,
                &payload,
                self.final_norm,
                &self.normed,
                WIDTH as u32,
                1,
                EPSILON,
            );
            norm_batch.commit_and_await().await?;
            let h_e = unsafe { &self.normed.as_slice::<f32>()[..WIDTH] };
            Ok(head.as_ref().map_or_else(
                || {
                    let d = dim.clamp(1, WIDTH);
                    let mut out = h_e[..d].to_vec();
                    let norm = out.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12);
                    for v in &mut out {
                        *v /= norm;
                    }
                    out
                },
                |h| h.project(h_e, dim),
            ))
        }
        .await;

        self.loop_depth = saved_loop_depth;
        self.reset();
        result
    }
}
