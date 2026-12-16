use super::{
    AnyMatrix, BufferCopyRequest, CommandBatch, EPSILON, FFN, MTP_VOCAB_SLICE, MetalBuffer,
    YowieEngine, ROPE_THETA, Rope, Sampler, WIDTH, slice_any_matrix,
};

impl YowieEngine {
    /// Async twin of `embed_tokens_into_hidden`: await GPU completion instead of
    /// blocking the worker thread (the caller CPU-splices the result right after).
    pub(super) async fn embed_tokens_into_hidden_async(
        &mut self,
        ids: &[u32],
    ) -> crate::Result<()> {
        let mut batch = CommandBatch::new(&self.ctx)?;
        self.encode_embed_tokens(&mut batch, ids);
        batch.commit_and_await().await?;
        Ok(())
    }

    #[expect(unsafe_code)]
    pub(super) fn encode_embed_tokens(&mut self, batch: &mut CommandBatch, ids: &[u32]) {
        let count = ids.len();
        unsafe {
            let dst = &mut self.token_ids_buf.as_mut_slice::<u32>()[..count];
            dst.copy_from_slice(ids);
        }
        self.encode_embed_gather(batch, &self.token_ids_buf, count);
    }

    /// Gather the embeddings of the first `count` token ids in `ids` into `hidden`.
    pub(super) fn encode_embed_gather(
        &self,
        batch: &mut CommandBatch,
        ids: &MetalBuffer,
        count: usize,
    ) {
        self.encode_embed_gather_into(batch, ids, &self.hidden, count);
    }

    pub(super) fn encode_embed_gather_into(
        &self,
        batch: &mut CommandBatch,
        ids: &MetalBuffer,
        dst: &MetalBuffer,
        count: usize,
    ) {
        let (emb_mat, rotated) = self.artifact.matrix_at(self.embed);
        match emb_mat {
            AnyMatrix::Bf16(m) => {
                self.proj
                    .embed_gather_bf16(batch, m, ids, dst, count as u32);
            }
            AnyMatrix::Int8(m) => {
                self.proj
                    .embed_gather_int8(batch, m, ids, dst, count as u32);
            }
            AnyMatrix::Ptq1(m) => {
                if rotated {
                    self.proj.embed_gather_ptq1_fwht512(
                        batch,
                        m,
                        ids,
                        &self.rot512_2048,
                        dst,
                        count as u32,
                    );
                } else {
                    self.proj
                        .embed_gather_ptq1(batch, m, ids, dst, count as u32);
                }
            }
            AnyMatrix::Int4(m) => {
                self.proj
                    .embed_gather_int4(batch, m, ids, dst, count as u32);
            }
            AnyMatrix::Int3(m) => {
                if rotated {
                    self.proj.embed_gather_int3_fwht512(
                        batch,
                        m,
                        ids,
                        &self.rot512_2048,
                        dst,
                        count as u32,
                    );
                } else {
                    self.proj
                        .embed_gather_int3(batch, m, ids, dst, count as u32);
                }
            }
        }
    }

    /// Encode one batched step of Yowie-2B's native 1-layer MTP drafter:
    /// `rows` pairs `(tok_ids[r], h_src[r])` written to `mtp_kv[mtp_slot_start .. +rows]`.
    /// When `compute_last_logits` is true, the final post-`mtp.norm` hidden row and the
    /// `lm_head[:MTP_VOCAB_SLICE]` logits are routed to row `out_row` of `mtp_h_buf` /
    /// `mtp_logits_buf` (row 0 is blitted over when `out_row > 0`), so a whole draft round can
    /// be sampled with one multi-row pass. `gather_ids` lets chained steps read their token id
    /// straight from a GPU buffer (the previous step's greedy `best_id`) instead of a
    /// host-written id, which is what allows chaining without a per-step sync.
    #[expect(unsafe_code)]
    pub(super) fn encode_mtp_step(
        &mut self,
        batch: &mut CommandBatch,
        tok_ids: &[u32],
        gather_ids: Option<&MetalBuffer>,
        h_src: (&MetalBuffer, usize),
        mtp_slot_start: usize,
        compute_last_logits: bool,
        out_row: u32,
    ) -> crate::Result<usize> {
        let (Some(mtp), Some(mtp_kv)) = (self.mtp, self.mtp_kv.as_ref()) else {
            return Ok(0);
        };
        let rows = tok_ids.len();
        if rows == 0 {
            return Ok(0);
        }
        let rows_u32 = rows as u32;
        let ids_buf = if let Some(buf) = gather_ids {
            buf.clone()
        } else {
            unsafe {
                let dst = &mut self.mtp_token_ids_buf.as_mut_slice::<u32>()[..rows];
                dst.copy_from_slice(tok_ids);
            }
            self.mtp_token_ids_buf.clone()
        };
        let payload = self.artifact.payload_buffer.clone();
        let mtp_k = mtp_kv.k_cache.clone();
        let mtp_v = mtp_kv.v_cache.clone();

        // 1. Embed `tok_ids` into `attn_out`, fused RMSNorm + `[embed || hidden]` -> `attn_qg` [rows, 4096].
        self.encode_embed_gather_into(batch, &ids_buf, &self.attn_out, rows);
        self.ops.mtp_pre_fc_concat(
            batch,
            (&self.attn_out, 0),
            h_src,
            (&payload, mtp.pre_fc_norm_embed),
            (&payload, mtp.pre_fc_norm_hidden),
            &self.attn_qg,
            WIDTH as u32,
            rows_u32,
            EPSILON,
        );
        // 2. FC `[2048, 4096]` -> `hidden` [rows, 2048], then pre-attention RMSNorm -> `normed`.
        self.project_layer_matrix(batch, mtp.fc, &self.attn_qg, &self.hidden, rows_u32)?;
        self.ops.rms_norm(
            batch,
            &self.hidden,
            &payload,
            mtp.input_norm,
            &self.normed,
            WIDTH as u32,
            rows_u32,
            EPSILON,
        );
        // 3. Full gated self-attention layer (`mtp.layers.0`) with stateful KV cache `mtp_kv`.
        // When `!compute_last_logits` (prefill chunks), only `K`/`V` persist in `mtp_kv`: skip `Q`,
        // attention, `o_proj`, and the entire MTP MLP.
        let (k_mat, k_rot) = self.artifact.matrix_at(mtp.k);
        let (v_mat, v_rot) = self.artifact.matrix_at(mtp.v);
        if !compute_last_logits {
            if !k_rot
                && !v_rot
                && let (AnyMatrix::Int4(k4), AnyMatrix::Int4(v4)) = (k_mat, v_mat)
            {
                self.proj.int4_matmul_concat2(
                    batch,
                    k4,
                    v4,
                    &self.normed,
                    &self.attn_k,
                    0,
                    &self.attn_v,
                    0,
                    rows_u32,
                );
            } else {
                self.project_layer_matrix(batch, mtp.k, &self.normed, &self.attn_k, rows_u32)?;
                self.project_layer_matrix(batch, mtp.v, &self.normed, &self.attn_v, rows_u32)?;
            }
            self.ops.prepare_attention_slot(
                batch,
                &self.attn_qg,
                &self.attn_k,
                &self.attn_v,
                (&payload, mtp.q_norm_at),
                (&payload, mtp.k_norm_at),
                &self.attn_q,
                &self.attn_gate,
                &mtp_k,
                &mtp_v,
                mtp_slot_start as u32,
                mtp_slot_start as u32,
                self.kv_format,
                EPSILON,
                ROPE_THETA,
                self.yarn_factor,
                rows_u32,
                Rope::Text(self.rope_delta),
            );
            return Ok(0);
        }

        let (q_mat, q_rot) = self.artifact.matrix_at(mtp.q);
        if !q_rot
            && !k_rot
            && !v_rot
            && let (AnyMatrix::Int4(q4), AnyMatrix::Int4(k4), AnyMatrix::Int4(v4)) =
                (q_mat, k_mat, v_mat)
        {
            self.proj.int4_matmul_concat3(
                batch,
                q4,
                k4,
                v4,
                &self.normed,
                &self.attn_qg,
                &self.attn_k,
                &self.attn_v,
                rows_u32,
            );
        } else {
            self.project_layer_matrix(batch, mtp.q, &self.normed, &self.attn_qg, rows_u32)?;
            self.project_layer_matrix(batch, mtp.k, &self.normed, &self.attn_k, rows_u32)?;
            self.project_layer_matrix(batch, mtp.v, &self.normed, &self.attn_v, rows_u32)?;
        }
        self.ops.prepare_attention_slot(
            batch,
            &self.attn_qg,
            &self.attn_k,
            &self.attn_v,
            (&payload, mtp.q_norm_at),
            (&payload, mtp.k_norm_at),
            &self.attn_q,
            &self.attn_gate,
            &mtp_k,
            &mtp_v,
            mtp_slot_start as u32,
            mtp_slot_start as u32,
            self.kv_format,
            EPSILON,
            ROPE_THETA,
            self.yarn_factor,
            rows_u32,
            Rope::Text(self.rope_delta),
        );
        // Only the final row (`rows - 1`) feeds attention output, MLP, and `lm_head`.
        // Blit that single row (`8 KiB`, non-overlapping for all `rows >= 2`) to slot 0 and run
        // the rest of the MTP layer at `tokens = 1` (using split-K `attn_decode` and `int4_mv_1`).
        if rows > 1 {
            let last_off = (rows - 1) * WIDTH * 4;
            batch.blit_buffer_copies([
                BufferCopyRequest {
                    source: &self.attn_q,
                    source_offset: last_off,
                    destination: &self.attn_q,
                    destination_offset: 0,
                    size: WIDTH * 4,
                },
                BufferCopyRequest {
                    source: &self.attn_gate,
                    source_offset: last_off,
                    destination: &self.attn_gate,
                    destination_offset: 0,
                    size: WIDTH * 4,
                },
                BufferCopyRequest {
                    source: &self.hidden,
                    source_offset: last_off,
                    destination: &self.hidden,
                    destination_offset: 0,
                    size: WIDTH * 4,
                },
            ])?;
        }
        let last_slot = (mtp_slot_start + rows - 1) as u32;
        self.ops.attention_causal_block(
            batch,
            &self.attn_q,
            &mtp_k,
            &mtp_v,
            &self.attn_gate,
            &self.attn_out,
            last_slot,
            1,
            self.kv_format,
            &self.workspace,
        );
        self.project_layer_matrix(batch, mtp.o, &self.attn_out, &self.branch, 1)?;
        // 4. Residual + post-attention RMSNorm + SwiGLU MLP (1 row only).
        self.ops.residual_add_rms(
            batch,
            &self.hidden,
            &self.branch,
            &payload,
            mtp.post_norm,
            &self.hidden_alt,
            &self.normed,
            WIDTH as u32,
            1,
            EPSILON,
        );
        let (gate_mat, gate_rot) = self.artifact.matrix_at(mtp.gate);
        let (up_mat, up_rot) = self.artifact.matrix_at(mtp.up);
        if !gate_rot && !up_rot {
            self.proj
                .matmul_swiglu(batch, gate_mat, up_mat, &self.normed, &self.ffn_prod, 1)?;
        } else {
            self.project_layer_matrix(batch, mtp.gate, &self.normed, &self.ffn_gate, 1)?;
            self.project_layer_matrix(batch, mtp.up, &self.normed, &self.ffn_up, 1)?;
            self.ops.swiglu(
                batch,
                &self.ffn_gate,
                &self.ffn_up,
                &self.ffn_prod,
                FFN as u32,
            );
        }
        self.project_layer_matrix(batch, mtp.down, &self.ffn_prod, &self.branch, 1)?;
        // 5. Final MTP RMSNorm directly into `mtp_h_buf[0]` -> shared `lm_head[:MTP_VOCAB_SLICE]`.
        self.ops.residual_add_rms(
            batch,
            &self.hidden_alt,
            &self.branch,
            &payload,
            mtp.norm,
            &self.hidden,
            &self.mtp_h_buf,
            WIDTH as u32,
            1,
            EPSILON,
        );
        let (lm_mat, lm_rot) = self.artifact.matrix_at(self.lm_head);
        let slice_vocab = (lm_mat.rows() as usize).min(MTP_VOCAB_SLICE);
        let sliced_lm = slice_any_matrix(lm_mat, slice_vocab as u32);
        if lm_rot {
            self.proj.rotate512(
                batch,
                &self.rot512_2048,
                &self.mtp_h_buf,
                &self.rotated_width,
                1,
                false,
            )?;
            self.proj
                .matmul(batch, sliced_lm, &self.rotated_width, &self.logits, 1)?;
        } else {
            self.proj
                .matmul(batch, sliced_lm, &self.mtp_h_buf, &self.logits, 1)?;
        }
        // Route the tail outputs to `out_row` so chained steps and the round's single multi-row
        // sampling pass each see their own row (in-order dispatches make the row-0 blit safe).
        if out_row > 0 {
            batch.blit_buffer_copies([BufferCopyRequest {
                source: &self.mtp_h_buf,
                source_offset: 0,
                destination: &self.mtp_h_buf,
                destination_offset: out_row as usize * WIDTH * 4,
                size: WIDTH * 4,
            }])?;
        }
        batch.blit_buffer_copies([BufferCopyRequest {
            source: &self.logits,
            source_offset: 0,
            destination: &self.mtp_logits_buf,
            destination_offset: out_row as usize * slice_vocab * 4,
            size: slice_vocab * 4,
        }])?;
        Ok(slice_vocab)
    }

    /// Per-draft-row repetition penalty + selection on `mtp_logits_buf` row `row` (bound at its
    /// byte offset, `rows = 1`). Greedy mode argmaxes into `greedy_out[0]`; stochastic mode
    /// top-k + GPU-samples into `sampled_ids[0]`. Either way the next chain step's embed gather
    /// reads the chosen id directly from the GPU buffer — the in-device feedback that lets a
    /// whole draft chain run inside one batch without a per-step host sync.
    #[expect(clippy::too_many_arguments)]
    pub(super) fn encode_mtp_row_sample(
        &mut self,
        batch: &mut CommandBatch,
        row: u32,
        slice_vocab: usize,
        stochastic: bool,
        top_k: usize,
        gpu_params: (f32, f32, f32),
        seed: u32,
        rep_len: Option<usize>,
    ) -> crate::Result<()> {
        let off = row as usize * slice_vocab * 4;
        if let Some(len) = rep_len {
            self.sampling.encode_repetition_penalty_prepped(
                batch,
                &self.mtp_logits_buf,
                off,
                len,
                slice_vocab,
                1,
                self.rep_penalty,
                0.10,
                self.presence_penalty,
            );
        }
        if stochastic {
            let (inv_temp, top_p, min_p) = gpu_params;
            self.sampling.encode_topk_rows(
                batch,
                &self.mtp_logits_buf,
                off,
                slice_vocab,
                1,
                top_k,
            )?;
            self.sampling.encode_sample_rows(
                batch,
                1,
                top_k,
                inv_temp,
                top_p,
                min_p,
                seed ^ row,
                row as usize * 4,
            )?;
        } else {
            self.sampling
                .encode_greedy_rows(batch, &self.mtp_logits_buf, off, slice_vocab, 1)?;
        }
        Ok(())
    }

    /// Encode the chained draft steps `1..=max_chain` of an MTP round into `batch` (the sync step
    /// at row 0 must already be encoded). Step `j` runs at `mtp_kv` slot `chain_base + j - 1`,
    /// reads its token id from the GPU selection buffer (greedy argmax or sampled id of row
    /// `j - 1`) and its hidden source from `mtp_h_buf` row `j - 1`, and writes its tail outputs
    /// to row `j`. Finishes with one multi-row selection pass over rows `0..=max_chain` for the
    /// CPU read. Returns the total row count `max_chain + 1`.
    pub(super) fn encode_mtp_chain(
        &mut self,
        batch: &mut CommandBatch,
        chain_base: usize,
        max_chain: usize,
        slice_vocab: usize,
        top_k: usize,
        gpu_params: (f32, f32, f32),
    ) -> crate::Result<usize> {
        let h_buf = self.mtp_h_buf.clone();
        let stochastic = top_k > 1;
        let ids_buf = if stochastic {
            self.sampling.sample_feedback_buffer().clone()
        } else {
            self.sampling.greedy_ids_buffer().clone()
        };
        let seed = chain_base as u32;
        let rep_len = if (self.rep_penalty - 1.0).abs() > 1e-4 || self.presence_penalty.abs() > 1e-4
        {
            self.sampling.prepare_repetition_penalty(
                &self.recent_token_counts,
                self.rep_penalty,
                0.10,
                self.presence_penalty,
            )
        } else {
            None
        };
        self.encode_mtp_row_sample(
            batch,
            0,
            slice_vocab,
            stochastic,
            top_k,
            gpu_params,
            seed,
            rep_len,
        )?;
        for j in 1..=max_chain {
            let slot = chain_base + j - 1;
            self.encode_mtp_step(
                batch,
                &[0],
                Some(&ids_buf),
                (&h_buf, (j - 1) * WIDTH * 4),
                slot,
                true,
                j as u32,
            )?;
            self.encode_mtp_row_sample(
                batch,
                j as u32,
                slice_vocab,
                stochastic,
                top_k,
                gpu_params,
                seed ^ (j as u32),
                rep_len,
            )?;
        }
        let n = max_chain + 1;
        if stochastic {
            self.sampling.encode_topk_rows(
                batch,
                &self.mtp_logits_buf,
                0,
                slice_vocab,
                n,
                top_k,
            )?;
        } else {
            self.sampling
                .encode_greedy_rows(batch, &self.mtp_logits_buf, 0, slice_vocab, n)?;
        }
        Ok(n)
    }

    /// Read MTP round rows 0..n after `encode_mtp_chain`: the draft tokens (greedy argmax or
    /// GPU-sampled ids) with their top-k q-distributions. Truncates after the first eos /
    /// low-confidence row (that row is kept as the last draft), matching the old per-step
    /// chaining behaviour.
    pub(super) fn read_mtp_round(
        &self,
        sampler: &Sampler,
        top_k: usize,
        n: usize,
    ) -> (Vec<u32>, Vec<Vec<(u32, f32)>>) {
        let toks_raw = if top_k == 1 {
            self.sampling
                .read_greedy_rows(n)
                .iter()
                .map(|g| (g.best_id, g.best_logit - g.second_logit))
                .collect::<Vec<_>>()
        } else {
            self.sampling
                .read_sampled_ids(n)
                .into_iter()
                .map(|id| (id, 0.0))
                .collect()
        };
        let mut toks = Vec::with_capacity(n);
        let mut dists = Vec::with_capacity(n);
        for (i, &(tok, margin)) in toks_raw.iter().enumerate() {
            let (dist, conf) = if top_k == 1 {
                (Vec::new(), 1.0 / (1.0 + (-margin.max(0.0)).exp()))
            } else {
                let d = sampler.distribution(self.sampling.read_topk_row(i, top_k));
                let top1 = d.first().map_or(0.0, |&(_, p)| p);
                (d, top1)
            };
            let eos = sampler.is_eos(tok);
            toks.push(tok);
            dists.push(dist);
            if eos || conf < 0.35 {
                break;
            }
        }
        (toks, dists)
    }
}
