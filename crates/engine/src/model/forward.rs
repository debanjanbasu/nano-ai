use super::{
    ANE_MAX_ROWS, ANE_MIN_ROWS, AneFfnOffload, AneState, AnyMatrix, BufferCopyRequest,
    CommandBatch, EPSILON, Error, FFN, FULL_INTERVAL, Instant, LAYERS, LT2_END_LAYER,
    LT2_START_LAYER, LoraTarget, MAX_VERIFY_TOKENS, MetalBuffer, Mixer, YowieEngine,
    QSA_DEFAULT_TOP_K_PAGES, QSA_PAGE_TOKENS, ROPE_THETA, Rope, VOCAB, WIDTH,
};

impl YowieEngine {
    /// Encode a forward step and await GPU completion asynchronously without blocking the worker thread.
    pub(super) async fn forward_step_async(
        &mut self,
        token_ids: Option<&[u32]>,
        tokens: usize,
        rope: Rope<'_>,
        speculative_verify: bool,
        compute_logits_rows: usize,
        sample_top_k: usize,
    ) -> crate::Result<()> {
        let (fut, ane_offload) = {
            let t = Instant::now();
            let (batch, ane_offload) = self.encode_forward_step(
                None,
                token_ids,
                tokens,
                rope,
                speculative_verify,
                compute_logits_rows,
                sample_top_k,
                !speculative_verify,
            )?;
            self.last_encode_ms = t.elapsed().as_secs_f64().mul_add(1e3, self.last_encode_ms);
            self.last_dispatches += u64::from(batch.dispatch_count());
            (batch.commit_and_await(), ane_offload)
        };
        fut.await?;
        self.finish_ane(ane_offload)
    }

    /// Hand a finished ANE offload back, or, when it failed, switch the ANE off and reset: the
    /// step's KV rows and in-place GDN state are garbage and must never be used or checkpointed.
    pub(super) fn finish_ane(
        &mut self,
        ane_offload: Option<Box<AneFfnOffload>>,
    ) -> crate::Result<()> {
        if let Some(ane) = ane_offload {
            if !ane.finish_and_check() {
                self.ane =
                    AneState::Off("ANE evaluation failed or produced non-finite values".into());
                self.reset();
                return Err(Error::AneFailed);
            }
            self.ane = AneState::Ready(ane);
        }
        Ok(())
    }

    /// Encode a single transformer layer (for primary pass `pass_idx == 0` or LT2 extra pass `pass_idx >= 1`).
    #[expect(unsafe_code)]
    #[allow(clippy::too_many_arguments, clippy::ref_option)]
    pub(super) fn encode_single_layer(
        &mut self,
        batch: &mut CommandBatch,
        layer: usize,
        pass_idx: usize,
        tokens: usize,
        rope: Rope<'_>,
        speculative_verify: bool,
        ane_offload: &Option<Box<AneFfnOffload>>,
        ane_next_layer: Option<usize>,
        fuse_next_norm: Option<usize>,
        fuse_final_lm_head: bool,
    ) -> crate::Result<()> {
        let tokens_u32 = tokens as u32;
        let lw = self.layers[layer];
        let payload = self.artifact.payload_buffer.clone();
        let has_lora = self.lora_active && self.aux.as_ref().is_some_and(|a| a.has_lora);
        let has_mlp_lora = self.lora_active && self.aux.as_ref().is_some_and(|a| a.has_mlp);

        if let Mixer::Attention {
            q,
            k,
            v,
            o,
            q_norm_at,
            k_norm_at,
        } = lw.mixer
        {
            // ANE attention projections when available: Q/K/V before the attention block,
            // O after it (see `encode_layer_attn_o`). Falls back to the GPU path otherwise.
            let ane_attn = ane_offload.as_ref().is_some_and(|a| {
                a.attn_ready() && tokens >= ANE_MIN_ROWS && !speculative_verify && !has_lora
            });
            let ane_qkv_done = if let Some(ane) = ane_offload.as_ref().filter(|_| ane_attn) {
                ane.encode_layer_attn_qkv(
                    batch,
                    &self.artifact,
                    layer,
                    &self.normed,
                    &self.attn_qg,
                    &self.attn_k,
                    &self.attn_v,
                    tokens_u32,
                )?
            } else {
                false
            };
            if !ane_qkv_done {
                let (q_mat, q_rot) = self.artifact.matrix_at(q);
                let (k_mat, k_rot) = self.artifact.matrix_at(k);
                let (v_mat, v_rot) = self.artifact.matrix_at(v);
                if !q_rot
                    && !k_rot
                    && !v_rot
                    && let (AnyMatrix::Int4(qm), AnyMatrix::Int4(km), AnyMatrix::Int4(vm)) =
                        (q_mat, k_mat, v_mat)
                {
                    self.proj.int4_matmul_concat3(
                        batch,
                        qm,
                        km,
                        vm,
                        &self.normed,
                        &self.attn_qg,
                        &self.attn_k,
                        &self.attn_v,
                        tokens_u32,
                    );
                } else if !q_rot && !k_rot && !v_rot {
                    batch.independent(|batch| {
                        self.proj
                            .matmul(batch, q_mat, &self.normed, &self.attn_qg, tokens_u32)?;
                        self.proj
                            .matmul(batch, k_mat, &self.normed, &self.attn_k, tokens_u32)?;
                        self.proj
                            .matmul(batch, v_mat, &self.normed, &self.attn_v, tokens_u32)
                    })?;
                } else {
                    self.project_layer_matrix(batch, q, &self.normed, &self.attn_qg, tokens_u32)?;
                    self.project_layer_matrix(batch, k, &self.normed, &self.attn_k, tokens_u32)?;
                    self.project_layer_matrix(batch, v, &self.normed, &self.attn_v, tokens_u32)?;
                }
            }
            if has_lora {
                self.apply_lora_if_active(
                    batch,
                    layer,
                    LoraTarget::QProj,
                    &self.normed,
                    &self.attn_qg,
                    tokens_u32,
                );
                self.apply_lora_if_active(
                    batch,
                    layer,
                    LoraTarget::KProj,
                    &self.normed,
                    &self.attn_k,
                    tokens_u32,
                );
                self.apply_lora_if_active(
                    batch,
                    layer,
                    LoraTarget::VProj,
                    &self.normed,
                    &self.attn_v,
                    tokens_u32,
                );
            }

            let (cache_k, cache_v, nvme_layer_idx) = if pass_idx == 0 {
                let attn_idx = layer / FULL_INTERVAL;
                let c = &self.attention_caches[attn_idx];
                (c.k_cache.clone(), c.v_cache.clone(), attn_idx)
            } else {
                let extra = pass_idx - 1;
                let lt2_attn_idx = (layer - LT2_START_LAYER) / FULL_INTERVAL;
                let c = &self.lt2_attention[extra][lt2_attn_idx];
                (
                    c.k_cache.clone(),
                    c.v_cache.clone(),
                    6 + extra * 3 + lt2_attn_idx,
                )
            };
            let hot_len = self.position.saturating_sub(self.hot_base_pos);
            let kv_pos = hot_len as u32;

            self.ops.prepare_attention_slot(
                batch,
                &self.attn_qg,
                &self.attn_k,
                &self.attn_v,
                (&payload, q_norm_at),
                (&payload, k_norm_at),
                &self.attn_q,
                &self.attn_gate,
                &cache_k,
                &cache_v,
                self.position as u32,
                kv_pos,
                self.kv_format,
                EPSILON,
                ROPE_THETA,
                self.yarn_factor,
                tokens_u32,
                rope,
            );

            if self.nvme_kv.has_spilled() {
                // Sparse 1M-context NVMe QSA retrieval: flush query, pick sink + top-K cold pages
                // from INT8 centroids, DMA them via `MTLIOCommandQueue`, append hot window, attend!
                let prev = std::mem::replace(batch, CommandBatch::new(&self.ctx)?);
                prev.commit_and_wait()?;
                let last_q_off = (tokens - 1) * 2048;
                let q_row =
                    unsafe { &self.attn_q.as_slice::<f32>()[last_q_off..last_q_off + 2048] };
                let max_spilled_page = (self.hot_base_pos / QSA_PAGE_TOKENS as usize) as u32;
                let page_ids =
                    self.nvme_kv
                        .select_top_k_pages(nvme_layer_idx, q_row, max_spilled_page);
                let slot_bytes = self.kv_format.token_bytes();
                let sparse_slots = QSA_DEFAULT_TOP_K_PAGES * QSA_PAGE_TOKENS as usize
                    + self.profile.hot_kv_capacity;
                let (mut sk, mut sv) = if let Some(pair) = self.sparse_kv.take() {
                    pair
                } else {
                    let bytes = sparse_slots * slot_bytes;
                    let dev = self.ctx.device();
                    (
                        MetalBuffer::empty(dev, bytes)?,
                        MetalBuffer::empty(dev, bytes)?,
                    )
                };
                let fetched_tokens =
                    self.nvme_kv
                        .fetch_pages_into(nvme_layer_idx, &page_ids, &mut sk, &mut sv)?;
                let hot_copy_bytes = (hot_len + tokens) * slot_bytes;
                let fetched_bytes = (fetched_tokens as usize) * slot_bytes;
                batch.blit_buffer_copies([
                    BufferCopyRequest {
                        source: &cache_k,
                        source_offset: 0,
                        destination: &sk,
                        destination_offset: fetched_bytes,
                        size: hot_copy_bytes,
                    },
                    BufferCopyRequest {
                        source: &cache_v,
                        source_offset: 0,
                        destination: &sv,
                        destination_offset: fetched_bytes,
                        size: hot_copy_bytes,
                    },
                ])?;
                self.ops.attention_causal_block(
                    batch,
                    &self.attn_q,
                    &sk,
                    &sv,
                    &self.attn_gate,
                    &self.attn_out,
                    fetched_tokens + hot_len as u32,
                    tokens_u32,
                    self.kv_format,
                    &self.workspace,
                );
                self.sparse_kv = Some((sk, sv));
            } else {
                self.ops.attention_causal_block(
                    batch,
                    &self.attn_q,
                    &cache_k,
                    &cache_v,
                    &self.attn_gate,
                    &self.attn_out,
                    hot_len as u32,
                    tokens_u32,
                    self.kv_format,
                    &self.workspace,
                );
            }

            let ane_o_done = if let Some(ane) = ane_offload.as_ref().filter(|_| ane_qkv_done) {
                ane.encode_layer_attn_o(batch, &self.attn_out, &self.branch, tokens_u32)?
            } else {
                false
            };
            if !ane_o_done {
                self.project_layer_matrix(batch, o, &self.attn_out, &self.branch, tokens_u32)?;
            }
            if has_lora {
                self.apply_lora_if_active(
                    batch,
                    layer,
                    LoraTarget::OProj,
                    &self.attn_out,
                    &self.branch,
                    tokens_u32,
                );
            }
        } else if let Mixer::Recurrent {
            qkv,
            z,
            a,
            b,
            out,
            conv_at,
            a_log_at,
            dt_bias_at,
            norm_at,
        } = lw.mixer
        {
            let rstate = if pass_idx == 0 {
                let rec_idx = layer - layer / FULL_INTERVAL;
                &self.recurrent[rec_idx]
            } else {
                let extra = pass_idx - 1;
                let rel = layer - LT2_START_LAYER;
                let lt2_rec_idx = rel - rel / FULL_INTERVAL;
                &self.lt2_recurrent[extra][lt2_rec_idx]
            };
            let (qkv_mat, qkv_rot) = self.artifact.matrix_at(qkv);
            let (z_mat, z_rot) = self.artifact.matrix_at(z);
            let (a_mat, _) = self.artifact.matrix_at(a);
            let (b_mat, _) = self.artifact.matrix_at(b);
            let qkv_dst = if speculative_verify {
                &rstate.tape_qkv
            } else {
                &self.qkv
            };
            if !qkv_rot
                && !z_rot
                && let (
                    AnyMatrix::Int4(qkvm),
                    AnyMatrix::Int4(zm),
                    AnyMatrix::Bf16(am),
                    AnyMatrix::Bf16(bm),
                ) = (qkv_mat, z_mat, a_mat, b_mat)
            {
                self.proj.int4_matmul_gdn(
                    batch,
                    qkvm,
                    zm,
                    am,
                    bm,
                    &self.normed,
                    qkv_dst,
                    &self.gdn_gate,
                    &self.alpha,
                    &self.raw_beta,
                    tokens_u32,
                )?;
            } else if !qkv_rot
                && !z_rot
                && let (AnyMatrix::Bf16(am), AnyMatrix::Bf16(bm)) = (a_mat, b_mat)
            {
                batch.independent(|batch| {
                    self.proj
                        .matmul(batch, qkv_mat, &self.normed, qkv_dst, tokens_u32)?;
                    self.proj
                        .matmul(batch, z_mat, &self.normed, &self.gdn_gate, tokens_u32)?;
                    self.proj.bf16_matmul_pair(
                        batch,
                        am,
                        bm,
                        &self.normed,
                        &self.alpha,
                        &self.raw_beta,
                        tokens_u32,
                    );
                    Ok::<(), yowie_metal::Error>(())
                })?;
            } else {
                self.project_layer_matrix(batch, qkv, &self.normed, qkv_dst, tokens_u32)?;
                self.project_layer_matrix(batch, z, &self.normed, &self.gdn_gate, tokens_u32)?;
                self.project_layer_matrix(batch, a, &self.normed, &self.alpha, tokens_u32)?;
                self.project_layer_matrix(batch, b, &self.normed, &self.raw_beta, tokens_u32)?;
            }
            if has_lora {
                self.apply_lora_if_active(
                    batch,
                    layer,
                    LoraTarget::InProjQkv,
                    &self.normed,
                    qkv_dst,
                    tokens_u32,
                );
                self.apply_lora_if_active(
                    batch,
                    layer,
                    LoraTarget::InProjZ,
                    &self.normed,
                    &self.gdn_gate,
                    tokens_u32,
                );
            }

            let (final_hist, final_st, conv_buf, dec_buf, beta_buf) = if speculative_verify {
                (
                    &rstate.rollback_history,
                    &rstate.rollback_state,
                    &rstate.tape_convolved,
                    &rstate.tape_decay,
                    &rstate.tape_beta,
                )
            } else {
                (
                    &rstate.history,
                    &rstate.state,
                    &self.convolved,
                    &self.decay,
                    &self.beta,
                )
            };

            self.ops.conv_l2_decay(
                batch,
                qkv_dst,
                (&payload, conv_at),
                &rstate.history,
                final_hist,
                conv_buf,
                (&payload, a_log_at),
                &self.alpha,
                (&payload, dt_bias_at),
                &self.raw_beta,
                dec_buf,
                beta_buf,
                tokens_u32,
                tokens_u32,
                EPSILON,
            );
            self.ops.gdn_recurrence(
                batch,
                conv_buf,
                dec_buf,
                beta_buf,
                &rstate.state,
                final_st,
                &self.gdn_out,
                tokens_u32,
                tokens_u32,
            );
            self.ops.gdn_postprocess(
                batch,
                &self.gdn_out,
                &self.gdn_gate,
                (&payload, norm_at),
                &self.attn_out,
                tokens_u32,
                EPSILON,
            );
            self.project_layer_matrix(batch, out, &self.attn_out, &self.branch, tokens_u32)?;
            if has_lora {
                self.apply_lora_if_active(
                    batch,
                    layer,
                    LoraTarget::GdnOutProj,
                    &self.attn_out,
                    &self.branch,
                    tokens_u32,
                );
            }
        }

        // Fused residual add + post-attention RMSNorm
        self.ops.residual_add_rms(
            batch,
            &self.hidden,
            &self.branch,
            &payload,
            lw.post_norm,
            &self.hidden_alt,
            &self.normed,
            WIDTH as u32,
            tokens_u32,
            EPSILON,
        );

        // Feed-forward SwiGLU (ANE offload for prefill chunks without MLP LoRA, or Metal GPU)
        let ran_on_ane = if !has_mlp_lora && let Some(ane) = ane_offload {
            ane.encode_layer_ffn(
                batch,
                &self.artifact,
                layer,
                ane_next_layer,
                &self.normed,
                &self.branch,
                tokens_u32,
            )?
        } else {
            false
        };
        if !ran_on_ane {
            let (gate_mat, gate_rot) = self.artifact.matrix_at(lw.gate);
            let (up_mat, up_rot) = self.artifact.matrix_at(lw.up);
            if !has_mlp_lora
                && !gate_rot
                && !up_rot
                && (tokens_u32 == 1
                    || matches!(
                        (gate_mat, up_mat),
                        (AnyMatrix::Int4(_), AnyMatrix::Int4(_))
                            | (AnyMatrix::Int3(_), AnyMatrix::Int3(_))
                    ))
            {
                self.proj.matmul_swiglu(
                    batch,
                    gate_mat,
                    up_mat,
                    &self.normed,
                    &self.ffn_prod,
                    tokens_u32,
                )?;
            } else {
                self.project_layer_matrix(
                    batch,
                    lw.gate,
                    &self.normed,
                    &self.ffn_gate,
                    tokens_u32,
                )?;
                self.project_layer_matrix(batch, lw.up, &self.normed, &self.ffn_up, tokens_u32)?;
                if has_mlp_lora {
                    self.apply_lora_if_active(
                        batch,
                        layer,
                        LoraTarget::GateProj,
                        &self.normed,
                        &self.ffn_gate,
                        tokens_u32,
                    );
                    self.apply_lora_if_active(
                        batch,
                        layer,
                        LoraTarget::UpProj,
                        &self.normed,
                        &self.ffn_up,
                        tokens_u32,
                    );
                }
                self.ops.swiglu(
                    batch,
                    &self.ffn_gate,
                    &self.ffn_up,
                    &self.ffn_prod,
                    (tokens * FFN) as u32,
                );
            }
            self.project_layer_matrix(batch, lw.down, &self.ffn_prod, &self.branch, tokens_u32)?;
            if has_mlp_lora {
                self.apply_lora_if_active(
                    batch,
                    layer,
                    LoraTarget::DownProj,
                    &self.ffn_prod,
                    &self.branch,
                    tokens_u32,
                );
            }
        }

        // Residual add (+ fused next-layer RMSNorm or fused final norm before lm_head)
        if let Some(next_norm_off) = fuse_next_norm {
            if ane_offload.is_none() {
                self.ops.residual_add_rms(
                    batch,
                    &self.hidden_alt,
                    &self.branch,
                    &payload,
                    next_norm_off,
                    &self.hidden,
                    &self.normed,
                    WIDTH as u32,
                    tokens_u32,
                    EPSILON,
                );
            } else {
                self.ops.residual_add(
                    batch,
                    &self.hidden_alt,
                    &self.branch,
                    &self.hidden,
                    (tokens * WIDTH) as u32,
                );
                self.ops.rms_norm(
                    batch,
                    &self.hidden,
                    &payload,
                    next_norm_off,
                    &self.normed,
                    WIDTH as u32,
                    tokens_u32,
                    EPSILON,
                );
            }
        } else if fuse_final_lm_head && ane_offload.is_none() {
            if self.artifact.matrix_at(self.lm_head).1 {
                self.ops.residual_add_rms_fwht512(
                    batch,
                    &self.hidden_alt,
                    &self.branch,
                    &payload,
                    self.final_norm,
                    &self.rot512_2048.signs,
                    &self.hidden,
                    &self.rotated_width,
                    WIDTH as u32,
                    tokens_u32,
                    EPSILON,
                );
            } else {
                self.ops.residual_add_rms(
                    batch,
                    &self.hidden_alt,
                    &self.branch,
                    &payload,
                    self.final_norm,
                    &self.hidden,
                    &self.normed,
                    WIDTH as u32,
                    tokens_u32,
                    EPSILON,
                );
            }
        } else {
            self.ops.residual_add(
                batch,
                &self.hidden_alt,
                &self.branch,
                &self.hidden,
                (tokens * WIDTH) as u32,
            );
        }
        Ok(())
    }

    /// Encode a forward step into `into` (or a fresh batch) and return the batch.
    pub(super) fn encode_forward_step(
        &mut self,
        into: Option<CommandBatch>,
        token_ids: Option<&[u32]>,
        tokens: usize,
        rope: Rope<'_>,
        speculative_verify: bool,
        compute_logits_rows: usize,
        sample_top_k: usize,
        allow_ane: bool,
    ) -> crate::Result<(CommandBatch, Option<Box<AneFfnOffload>>)> {
        if tokens > self.profile.prefill_rows {
            return Err(Error::InvalidArgument(format!(
                "chunk tokens {tokens} exceeds prefill_rows {}",
                self.profile.prefill_rows
            )));
        }
        let tokens_u32 = tokens as u32;
        self.ensure_kv_capacity(self.position + tokens)?;
        if tokens > MAX_VERIFY_TOKENS {
            self.artifact.prefetch();
        }
        let has_mlp_lora = self.lora_active && self.aux.as_ref().is_some_and(|a| a.has_mlp);
        let mut ane_offload = if allow_ane
            && !speculative_verify
            && !has_mlp_lora
            && !self.nvme_kv.has_spilled()
            && (ANE_MIN_ROWS..=ANE_MAX_ROWS).contains(&tokens)
        {
            self.take_ane()
        } else {
            None
        };
        let mut batch = match into {
            Some(batch) => batch,
            None if tokens > MAX_VERIFY_TOKENS && ane_offload.is_none() => {
                CommandBatch::new_concurrent(&self.ctx)?
            }
            None => CommandBatch::new(&self.ctx)?,
        };
        // Small-token serial steps: submit every 6 layers so the GPU starts early segments
        // while the CPU encodes the rest. `begin_segment` puts a queue-order barrier at the
        // head of the next segment, preserving the serial dependencies (same pattern as the
        // `submit_and_renew` call in decode.rs before a verify block). ANE is excluded because
        // its FFN signal/wait_event handoff must stay within one segment; unreachable here
        // today (ANE needs at least ANE_MIN_ROWS rows) but guard if constants change.
        let renew_every_6 =
            MAX_VERIFY_TOKENS >= tokens && !batch.overlapping() && ane_offload.is_none();
        let mut layers_done = 0usize;
        if let Some(ids) = token_ids {
            self.encode_embed_tokens(&mut batch, ids);
        }
        if let Some(ane) = &ane_offload {
            ane.reset_status();
            if !ane
                .stage_layer(&mut batch, &self.artifact, 0, 0)
                .unwrap_or(false)
                && let Some(a) = ane_offload.take()
            {
                self.ane = AneState::Ready(a);
            }
        }

        let payload = self.artifact.payload_buffer.clone();
        let active_loops = if self.lt2.is_some() {
            self.loop_depth
        } else {
            1
        };

        // Initial input RMSNorm for layer 0
        self.ops.rms_norm(
            &mut batch,
            &self.hidden,
            &payload,
            self.layers[0].input_norm,
            &self.normed,
            WIDTH as u32,
            tokens_u32,
            EPSILON,
        );

        // 1. Entry block: layers 0..LT2_START_LAYER (0..4)
        for layer in 0..LT2_START_LAYER {
            let next_norm = Some(self.layers[layer + 1].input_norm);
            self.encode_single_layer(
                &mut batch,
                layer,
                0,
                tokens,
                rope,
                speculative_verify,
                &ane_offload,
                Some(layer + 1),
                next_norm,
                false,
            )?;
            layers_done += 1;
            if renew_every_6 && layers_done % 6 == 0 {
                batch.submit_and_renew()?;
            }
        }

        // Snapshot `h_pre` before the middle block if LT2 looping is active (`T >= 2`).
        if active_loops > 1
            && let Some(h_pre) = &self.lt2_h_pre
        {
            batch.blit_buffer_copies([BufferCopyRequest {
                source: &self.hidden,
                source_offset: 0,
                destination: h_pre,
                destination_offset: 0,
                size: tokens * WIDTH * 4,
            }])?;
        }

        // 2. Adaptive Middle Block (`layers 4..16`), looped `T = active_loops` (`1..=3`) times!
        for pass in 0..active_loops {
            let is_last_pass = pass + 1 == active_loops;
            if pass > 0
                && let Some(lt2) = self.lt2
                && let (Some(h_pre), Some(lt2_mid)) = (self.lt2_h_pre.clone(), self.lt2_mid.clone())
            {
                let extra = pass - 1;
                self.ops.rms_norm(
                    &mut batch,
                    &self.hidden,
                    &payload,
                    lt2.bridge_norm,
                    &self.normed,
                    WIDTH as u32,
                    tokens_u32,
                    EPSILON,
                );
                let (down_mat, _) = self.artifact.matrix_at(lt2.bridge_down);
                let (up_mat, _) = self.artifact.matrix_at(lt2.bridge_up);
                self.proj
                    .matmul(&mut batch, down_mat, &self.normed, &lt2_mid, tokens_u32)?;
                self.ops
                    .lt2_silu(&mut batch, &lt2_mid, (tokens * lt2.rank) as u32);
                self.proj
                    .matmul(&mut batch, up_mat, &lt2_mid, &self.branch, tokens_u32)?;
                self.ops.lt2_bridge_mix(
                    &mut batch,
                    &h_pre,
                    &self.branch,
                    (&payload, lt2.step_gate[extra]),
                    &self.hidden,
                    WIDTH as u32,
                    tokens_u32,
                );
                self.ops.rms_norm(
                    &mut batch,
                    &self.hidden,
                    &payload,
                    self.layers[LT2_START_LAYER].input_norm,
                    &self.normed,
                    WIDTH as u32,
                    tokens_u32,
                    EPSILON,
                );
            }
            for layer in LT2_START_LAYER..LT2_END_LAYER {
                let is_block_end = layer + 1 == LT2_END_LAYER;
                let next_norm = if !is_block_end {
                    Some(self.layers[layer + 1].input_norm)
                } else if is_last_pass {
                    Some(self.layers[LT2_END_LAYER].input_norm)
                } else {
                    None
                };
                let ane_next = if !is_block_end {
                    Some(layer + 1)
                } else if is_last_pass {
                    Some(LT2_END_LAYER)
                } else {
                    Some(LT2_START_LAYER)
                };
                self.encode_single_layer(
                    &mut batch,
                    layer,
                    pass,
                    tokens,
                    rope,
                    speculative_verify,
                    &ane_offload,
                    ane_next,
                    next_norm,
                    false,
                )?;
                layers_done += 1;
                if renew_every_6 && layers_done % 6 == 0 {
                    batch.submit_and_renew()?;
                }
            }
        }

        // Evaluate LT2 halting confidence on the last row exiting the middle block.
        if let (Some(lt2), Some(halt_out)) = (self.lt2, &self.lt2_halt_out) {
            let last_row_off = (tokens - 1) * WIDTH * 4;
            self.ops.lt2_halt_score(
                &mut batch,
                (&self.hidden, last_row_off),
                (&payload, lt2.halt_norm),
                (&payload, lt2.halt_w),
                (&payload, lt2.halt_b),
                halt_out,
                WIDTH as u32,
                EPSILON,
            );
        }

        // 3. Exit block: layers LT2_END_LAYER..LAYERS (16..24)
        for layer in LT2_END_LAYER..LAYERS {
            let is_last = layer + 1 == LAYERS;
            let next_norm = (!is_last).then(|| self.layers[layer + 1].input_norm);
            let ane_next = (!is_last).then_some(layer + 1);
            let fuse_final = is_last && compute_logits_rows == tokens;
            self.encode_single_layer(
                &mut batch,
                layer,
                0,
                tokens,
                rope,
                speculative_verify,
                &ane_offload,
                ane_next,
                next_norm,
                fuse_final,
            )?;
            layers_done += 1;
            if renew_every_6 && layers_done % 6 == 0 && !is_last {
                batch.submit_and_renew()?;
            }
        }

        if compute_logits_rows > 0 {
            let (lm_mat, lm_rot) = self.artifact.matrix_at(self.lm_head);
            let (norm_off, norm_rows) = if compute_logits_rows == tokens {
                (0, tokens_u32)
            } else {
                ((tokens - 1) * WIDTH * 4, 1)
            };
            if lm_rot {
                if compute_logits_rows != tokens || ane_offload.is_some() {
                    self.ops.rms_norm_fwht512_at(
                        &mut batch,
                        &self.hidden,
                        norm_off,
                        &payload,
                        self.final_norm,
                        &self.rot512_2048.signs,
                        &self.rotated_width,
                        WIDTH as u32,
                        norm_rows,
                        EPSILON,
                    );
                }
                if self.mtp.is_some()
                    && compute_logits_rows == tokens
                    && tokens <= MAX_VERIFY_TOKENS + 1
                {
                    self.ops.rms_norm(
                        &mut batch,
                        &self.hidden,
                        &payload,
                        self.final_norm,
                        &self.mtp_h_buf,
                        WIDTH as u32,
                        tokens_u32,
                        EPSILON,
                    );
                }
                self.proj.matmul(
                    &mut batch,
                    lm_mat,
                    &self.rotated_width,
                    &self.logits,
                    norm_rows,
                )?;
            } else {
                if compute_logits_rows != tokens || ane_offload.is_some() {
                    self.ops.rms_norm_at(
                        &mut batch,
                        &self.hidden,
                        norm_off,
                        &payload,
                        self.final_norm,
                        &self.normed,
                        WIDTH as u32,
                        norm_rows,
                        EPSILON,
                    );
                }
                if self.mtp.is_some()
                    && compute_logits_rows == tokens
                    && tokens <= MAX_VERIFY_TOKENS + 1
                {
                    batch.blit_buffer_copies([BufferCopyRequest {
                        source: &self.normed,
                        source_offset: 0,
                        destination: &self.mtp_h_buf,
                        destination_offset: 0,
                        size: tokens * WIDTH * 4,
                    }])?;
                }
                self.proj
                    .matmul(&mut batch, lm_mat, &self.normed, &self.logits, norm_rows)?;
            }
        }

        if sample_top_k > 0 && compute_logits_rows > 0 {
            if !self.dry_scratch.is_empty() {
                let freq_pen = 0.10_f32;
                self.sampling.encode_repetition_penalty(
                    &mut batch,
                    &self.logits,
                    0,
                    &self.dry_scratch,
                    VOCAB,
                    compute_logits_rows,
                    self.rep_penalty,
                    freq_pen,
                    self.presence_penalty,
                );
            }
            if sample_top_k == 1 {
                self.sampling.encode_greedy_rows(
                    &mut batch,
                    &self.logits,
                    0,
                    VOCAB,
                    compute_logits_rows,
                )?;
            } else {
                self.sampling.encode_topk_rows(
                    &mut batch,
                    &self.logits,
                    0,
                    VOCAB,
                    compute_logits_rows,
                    sample_top_k,
                )?;
            }
        }
        Ok((batch, ane_offload))
    }
}
