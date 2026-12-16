use super::{
    BufferCopyRequest, CommandBatch, Error, FullAttentionCache, KV_HEADS, KvFormat, LoraTarget,
    MAX_CONTEXT_TOKENS, MatrixHandle, MetalBuffer, NATIVE_CONTEXT_TOKENS, YowieEngine, PageCentroid,
    QSA_PAGE_TOKENS, QSA_SUBBLOCK_TOKENS, QSA_SUBBLOCKS_PER_PAGE, WIDTH,
};

impl YowieEngine {
    pub(super) fn project_layer_matrix(
        &self,
        batch: &mut CommandBatch,
        handle: MatrixHandle,
        input: &MetalBuffer,
        output: &MetalBuffer,
        tokens: u32,
    ) -> crate::Result<()> {
        let (mat, rotated) = self.artifact.matrix_at(handle);
        if rotated {
            if mat.columns() != WIDTH as u32 {
                return Err(Error::InvalidFormat(format!(
                    "unsupported rotated matrix width {}",
                    mat.columns()
                )));
            }
            self.proj.rotate512(
                batch,
                &self.rot512_2048,
                input,
                &self.rotated_width,
                tokens,
                false,
            )?;
            Ok(self
                .proj
                .matmul(batch, mat, &self.rotated_width, output, tokens)?)
        } else {
            Ok(self.proj.matmul(batch, mat, input, output, tokens)?)
        }
    }

    pub(super) fn apply_lora_if_active(
        &self,
        batch: &mut CommandBatch,
        layer: usize,
        target: LoraTarget,
        input: &MetalBuffer,
        output: &MetalBuffer,
        tokens: u32,
    ) {
        if self.lora_active
            && let Some(aux) = &self.aux
            && let Some(mat) = aux.matrix(layer, target)
        {
            self.lora_kernels
                .apply(batch, mat, input, &self.lora_mid, output, tokens);
        }
    }

    /// Ensure hot KV capacity for `needed` total sequence tokens, growing up to
    /// `profile.hot_kv_capacity` in RAM and spilling older 64-token pages to `NVMe` beyond that
    /// (up to `MAX_CONTEXT_TOKENS = 1,048,576`).
    pub(super) fn ensure_kv_capacity(&mut self, needed: usize) -> crate::Result<()> {
        if needed > MAX_CONTEXT_TOKENS {
            return Err(Error::InvalidArgument(format!(
                "sequence length {needed} exceeds the {MAX_CONTEXT_TOKENS}-token context window"
            )));
        }
        // Enable 4x Dynamic YaRN smoothly once the sequence exceeds 262,144 native tokens.
        if needed > NATIVE_CONTEXT_TOKENS as usize {
            let target_factor = ((needed as f32) / (NATIVE_CONTEXT_TOKENS as f32)).clamp(1.0, 4.0);
            if target_factor > self.yarn_factor {
                self.yarn_factor = target_factor;
            }
        }
        let hot_cap = self.profile.hot_kv_capacity;
        let hot_needed = needed.saturating_sub(self.hot_base_pos);
        if hot_needed <= self.kv_capacity {
            self.apply_kv_format_for_position(needed)?;
            return Ok(());
        }
        if hot_needed <= hot_cap {
            self.apply_kv_format_for_position(needed)?;
            if hot_needed <= self.kv_capacity {
                return Ok(());
            }
            let new_cap = hot_needed.next_power_of_two().min(hot_cap);
            self.grow_hot_kv_buffers(new_cap)?;
            return Ok(());
        }
        if self.kv_format != KvFormat::Q4 {
            self.convert_hot_kv_to_q4()?;
        }
        if self.kv_capacity < hot_cap {
            self.grow_hot_kv_buffers(hot_cap)?;
        }
        let incoming = needed.saturating_sub(self.position);
        self.spill_hot_kv_pages(incoming)
    }

    pub(super) fn grow_hot_kv_buffers(&mut self, new_cap: usize) -> crate::Result<()> {
        let new_bytes = new_cap * self.kv_format.token_bytes();
        let hot_used = self.position.saturating_sub(self.hot_base_pos);
        let used_bytes = hot_used * self.kv_format.token_bytes();
        let dev = self.ctx.device();
        let mut batch = CommandBatch::new(&self.ctx)?;
        let mut grow_vec = |caches: &mut Vec<FullAttentionCache>| -> crate::Result<()> {
            let mut new_caches = Vec::with_capacity(caches.len());
            for old in caches.iter() {
                let nk = MetalBuffer::empty(dev, new_bytes)?;
                let nv = MetalBuffer::empty(dev, new_bytes)?;
                if used_bytes > 0 {
                    batch.blit_buffer_copies([
                        BufferCopyRequest {
                            source: &old.k_cache,
                            source_offset: 0,
                            destination: &nk,
                            destination_offset: 0,
                            size: used_bytes,
                        },
                        BufferCopyRequest {
                            source: &old.v_cache,
                            source_offset: 0,
                            destination: &nv,
                            destination_offset: 0,
                            size: used_bytes,
                        },
                    ])?;
                }
                new_caches.push(FullAttentionCache {
                    k_cache: nk,
                    v_cache: nv,
                });
            }
            *caches = new_caches;
            Ok(())
        };
        grow_vec(&mut self.attention_caches)?;
        for pass_caches in &mut self.lt2_attention {
            grow_vec(pass_caches)?;
        }
        if let Some(mtp_cache) = &mut self.mtp_kv {
            let nk = MetalBuffer::empty(dev, new_bytes)?;
            let nv = MetalBuffer::empty(dev, new_bytes)?;
            let mtp_used_bytes = self.mtp_pos.min(self.kv_capacity) * self.kv_format.token_bytes();
            if mtp_used_bytes > 0 {
                batch.blit_buffer_copies([
                    BufferCopyRequest {
                        source: &mtp_cache.k_cache,
                        source_offset: 0,
                        destination: &nk,
                        destination_offset: 0,
                        size: mtp_used_bytes,
                    },
                    BufferCopyRequest {
                        source: &mtp_cache.v_cache,
                        source_offset: 0,
                        destination: &nv,
                        destination_offset: 0,
                        size: mtp_used_bytes,
                    },
                ])?;
            }
            mtp_cache.k_cache = nk;
            mtp_cache.v_cache = nv;
        }
        if used_bytes > 0 || self.mtp_pos > 0 {
            batch.commit_and_wait()?;
        }
        self.kv_capacity = new_cap;
        Ok(())
    }

    /// Re-quantize live Q8 hot KV slots in-place into Q4 buffers before the first `NVMe` spill.
    #[expect(unsafe_code)]
    pub(super) fn convert_hot_kv_to_q4(&mut self) -> crate::Result<()> {
        if self.kv_format == KvFormat::Q4 {
            return Ok(());
        }
        let hot_used = self.position.saturating_sub(self.hot_base_pos);
        let q4_bytes = self.kv_capacity * KvFormat::Q4.token_bytes();
        let dev = self.ctx.device();
        let convert_buf = |src: &[u8], dst: &mut [u8]| {
            for t in 0..hot_used {
                let srow = &src[t * 544..(t + 1) * 544];
                let drow = &mut dst[t * 288..(t + 1) * 288];
                for head in 0..2 {
                    for blk in 0..8 {
                        let s_off = 512 + (head * 8 + blk) * 2;
                        let q8_scale =
                            half::f16::from_le_bytes([srow[s_off], srow[s_off + 1]]).to_f32();
                        let q4_scale = (q8_scale * (127.0 / 7.0)).min(65504.0);
                        let inv = if q4_scale > 0.0 {
                            q8_scale / q4_scale
                        } else {
                            0.0
                        };
                        let d_soff = 256 + (head * 8 + blk) * 2;
                        drow[d_soff..d_soff + 2]
                            .copy_from_slice(&half::f16::from_f32(q4_scale).to_le_bytes());
                        for p in 0..16 {
                            let i0 = srow[head * 256 + blk * 32 + p * 2].cast_signed();
                            let i1 = srow[head * 256 + blk * 32 + p * 2 + 1].cast_signed();
                            let q0 = ((f32::from(i0) * inv).round() + 8.0).clamp(0.0, 15.0) as u8;
                            let q1 = ((f32::from(i1) * inv).round() + 8.0).clamp(0.0, 15.0) as u8;
                            drow[head * 128 + blk * 16 + p] = q0 | (q1 << 4);
                        }
                    }
                }
            }
        };
        // Stage every Q4 buffer before swapping any: if an allocation fails, all old
        // Q8 buffers stay in place and the error propagates to the caller. The
        // requantization itself is embarrassingly parallel across caches (disjoint
        // buffers), so run it on scoped threads.
        let count = self.attention_caches.len()
            + self.lt2_attention.iter().map(Vec::len).sum::<usize>()
            + usize::from(self.mtp_kv.is_some());
        let mut staged: Vec<(MetalBuffer, MetalBuffer)> = Vec::with_capacity(count);
        for _ in 0..count {
            staged.push((
                MetalBuffer::empty(dev, q4_bytes)?,
                MetalBuffer::empty(dev, q4_bytes)?,
            ));
        }
        let mut caches: Vec<&mut FullAttentionCache> = Vec::with_capacity(count);
        caches.extend(self.attention_caches.iter_mut());
        for pass in &mut self.lt2_attention {
            caches.extend(pass.iter_mut());
        }
        if let Some(mtp_cache) = &mut self.mtp_kv {
            caches.push(mtp_cache);
        }
        if hot_used > 0 {
            // `MetalBuffer` is not `Sync`, so hand each thread raw pointers into the
            // disjoint, stable old/new allocations (both outlive the scope join).
            let mut jobs: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(count * 2);
            for (cache, (nk, nv)) in caches.iter().zip(&staged) {
                for (old, new) in [(&cache.k_cache, nk), (&cache.v_cache, nv)] {
                    let s = unsafe { old.as_slice::<u8>() };
                    let d = unsafe { new.as_slice::<u8>() };
                    jobs.push((s.as_ptr() as usize, d.as_ptr() as usize, s.len(), d.len()));
                }
            }
            std::thread::scope(|scope| {
                for (sp, dp, slen, dlen) in jobs {
                    scope.spawn(move || {
                        let src = unsafe { std::slice::from_raw_parts(sp as *const u8, slen) };
                        let dst = unsafe { std::slice::from_raw_parts_mut(dp as *mut u8, dlen) };
                        convert_buf(src, dst);
                    });
                }
            });
        }
        for (cache, (nk, nv)) in caches.into_iter().zip(staged) {
            cache.k_cache = nk;
            cache.v_cache = nv;
        }
        if let Some(disk) = self.disk_cache.take() {
            self.disk_cache = disk.reopen(KvFormat::Q4);
        }
        self.kv_format = KvFormat::Q4;
        self.prefix_cache.clear();
        Ok(())
    }

    /// Spill oldest complete 64-token pages from hot RAM buffers into `QsaNvmeKvStore` (`F_NOCACHE`),
    /// record their INT8 key centroids in RAM, and shift remaining hot slots to index 0.
    #[expect(unsafe_code)]
    pub(super) fn spill_hot_kv_pages(&mut self, incoming: usize) -> crate::Result<()> {
        let page_toks = QSA_PAGE_TOKENS as usize;
        let hot_used = self.position.saturating_sub(self.hot_base_pos);
        let overflow = (hot_used + incoming).saturating_sub(self.kv_capacity);
        if overflow == 0 {
            return Ok(());
        }
        let min_pages = overflow.div_ceil(page_toks);
        let target_pages = min_pages.max((self.kv_capacity / 4) / page_toks).max(1);
        let avail_pages = hot_used / page_toks;
        let pages_to_spill = target_pages.min(avail_pages);
        if pages_to_spill == 0 {
            return Err(Error::InvalidArgument(format!(
                "incoming chunk ({incoming}) exceeds hot KV capacity ({})",
                self.kv_capacity
            )));
        }
        let spill_tokens = pages_to_spill * page_toks;
        let base_page_id = (self.hot_base_pos / page_toks) as u32;
        let active_extra = self.loop_depth.saturating_sub(1);

        let mut spill_layer =
            |nvme_layer_idx: usize, cache: &FullAttentionCache| -> crate::Result<()> {
                let sub_i8_bytes = (KV_HEADS as usize) * 256;
                let sub_sc_bytes = (KV_HEADS as usize) * 4;
                // One batch for every page of this layer: each centroid kernel writes a disjoint
                // scratch region (per-page i8 + scales slice), so the dispatches are independent
                // and a single barrier after encoding suffices (serial batches already barrier
                // per dispatch; the barrier cost is negligible next to the removed per-page
                // commits and NVMe syscalls).
                let page_i8_bytes = QSA_SUBBLOCKS_PER_PAGE * sub_i8_bytes;
                let page_sc_bytes = QSA_SUBBLOCKS_PER_PAGE * sub_sc_bytes;
                let scratch_i8 =
                    MetalBuffer::empty(self.ctx.device(), page_i8_bytes * pages_to_spill)?;
                let scratch_sc =
                    MetalBuffer::empty(self.ctx.device(), page_sc_bytes * pages_to_spill)?;
                let mut batch = CommandBatch::new(&self.ctx)?;
                batch.independent(|b| -> crate::Result<()> {
                    for p in 0..pages_to_spill {
                        let slot = (p * page_toks) as u32;
                        for sb in 0..QSA_SUBBLOCKS_PER_PAGE {
                            self.ops.kv_page_centroid_at(
                                b,
                                &cache.k_cache,
                                (
                                    &scratch_i8,
                                    p * page_i8_bytes + sb * sub_i8_bytes,
                                ),
                                (
                                    &scratch_sc,
                                    p * page_sc_bytes + sb * sub_sc_bytes,
                                ),
                                slot + (sb as u32) * QSA_SUBBLOCK_TOKENS,
                                QSA_SUBBLOCK_TOKENS,
                                self.kv_format,
                            );
                        }
                    }
                    Ok(())
                })?;
                batch.commit_and_wait()?;

                // Read back every page's centroids, then one batched NVMe write for the whole layer.
                let mut centroids: Vec<PageCentroid> = Vec::with_capacity(pages_to_spill);
                unsafe {
                    let qi = scratch_i8.as_slice::<i8>();
                    let sc = scratch_sc.as_slice::<f32>();
                    for p in 0..pages_to_spill {
                        let mut centroid = PageCentroid::default();
                        for sb in 0..QSA_SUBBLOCKS_PER_PAGE {
                            let i8_base = p * page_i8_bytes + sb * sub_i8_bytes;
                            // `sc` is an f32 slice but the kernel bind offset is in bytes, so the
                            // page term must be `page_sc_bytes / 4` floats (the sub-term already is).
                            let sc_base = (p * page_sc_bytes + sb * sub_sc_bytes) / 4;
                            centroid.blocks[sb]
                                .i8_vecs
                                .copy_from_slice(&qi[i8_base..i8_base + sub_i8_bytes]);
                            centroid.blocks[sb].scales[0] = sc[sc_base];
                            centroid.blocks[sb].scales[1] = sc[sc_base + 1];
                        }
                        centroids.push(centroid);
                    }
                }
                let page_ids: Vec<u32> = (0..pages_to_spill as u32)
                    .map(|p| base_page_id + p)
                    .collect();
                for (p, centroid) in centroids.into_iter().enumerate() {
                    self.nvme_kv
                        .set_page_centroid(nvme_layer_idx, page_ids[p], centroid);
                }
                self.nvme_kv.spill_pages_batched(
                    nvme_layer_idx,
                    &page_ids,
                    &cache.k_cache,
                    &cache.v_cache,
                    0,
                    QSA_PAGE_TOKENS,
                )?;
                Ok(())
            };

        for idx in 0..self.attention_caches.len() {
            let ck = self.attention_caches[idx].k_cache.clone();
            let cv = self.attention_caches[idx].v_cache.clone();
            spill_layer(
                idx,
                &FullAttentionCache {
                    k_cache: ck,
                    v_cache: cv,
                },
            )?;
        }
        for extra in 0..active_extra {
            for idx in 0..self.lt2_attention[extra].len() {
                let ck = self.lt2_attention[extra][idx].k_cache.clone();
                let cv = self.lt2_attention[extra][idx].v_cache.clone();
                spill_layer(
                    6 + extra * 3 + idx,
                    &FullAttentionCache {
                        k_cache: ck,
                        v_cache: cv,
                    },
                )?;
            }
        }

        let remain_tokens = hot_used - spill_tokens;
        if remain_tokens > 0 {
            let slot_bytes = self.kv_format.token_bytes();
            let src_off = spill_tokens * slot_bytes;
            let len = remain_tokens * slot_bytes;
            let shift_buf = |buf: &mut MetalBuffer| unsafe {
                let s = buf.as_mut_slice::<u8>();
                s.copy_within(src_off..src_off + len, 0);
            };
            for c in &mut self.attention_caches {
                shift_buf(&mut c.k_cache);
                shift_buf(&mut c.v_cache);
            }
            for extra in 0..active_extra {
                for c in &mut self.lt2_attention[extra] {
                    shift_buf(&mut c.k_cache);
                    shift_buf(&mut c.v_cache);
                }
            }
        }
        self.hot_base_pos += spill_tokens;
        Ok(())
    }

    /// Switch the KV cache to Q4 once the context grows past `profile.kv_q8_max_tokens`.
    pub(super) fn apply_kv_format_for_position(&mut self, needed: usize) -> crate::Result<()> {
        if needed <= self.profile.kv_q8_max_tokens || self.kv_format != KvFormat::Q8 {
            return Ok(());
        }
        if self.position > 0 {
            self.convert_hot_kv_to_q4()
        } else {
            if let Some(disk) = self.disk_cache.take() {
                self.disk_cache = disk.reopen(KvFormat::Q4);
            }
            self.kv_format = KvFormat::Q4;
            self.prefix_cache.clear();
            self.reallocate_kv_buffers();
            Ok(())
        }
    }
}
