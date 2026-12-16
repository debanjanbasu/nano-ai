use super::{
    BufferCopyRequest, CONV_CHANNELS, CommandBatch, Error, GDN_DIM, GDN_HEADS, MetalBuffer,
    YowieEngine, PrefixCheckpoint, WIDTH,
};

/// Encoded checkpoint copy batch plus the buffers it fills; created by
/// `save_checkpoint_prep`, committed (sync or async), then `finish_save_checkpoint`.
struct CheckpointPrep {
    batch: Option<CommandBatch>,
    tokens: Vec<u32>,
    rope_delta: i32,
    recurrent: Vec<(MetalBuffer, MetalBuffer)>,
    attn_kv: Vec<(MetalBuffer, MetalBuffer)>,
    mtp_kv: Option<(MetalBuffer, MetalBuffer)>,
    mtp_h_last: Option<MetalBuffer>,
    last_used_tick: u64,
    pinned_system: bool,
}

/// Encoded restore blits plus the state the finisher applies after commit.
enum RestorePrep {
    /// Fully applied already (resident reuse or reset); value is the reused prefix length.
    Ready(usize),
    Restored(Box<RestoreBatch>),
}

struct RestoreBatch {
    batch: Option<CommandBatch>,
    mtp_batch: Option<CommandBatch>,
    ckpt_idx: usize,
    matched: usize,
    restored_mtp_len: usize,
    rope_delta: i32,
    tokens: Vec<u32>,
}

impl YowieEngine {
    pub fn reset(&mut self) {
        self.position = 0;
        self.mtp_pos = 0;
        self.hot_base_pos = 0;
        self.rope_delta = 0;
        self.yarn_factor = 1.0;
        self.active_tokens.clear();
        self.recent_token_counts.clear();
        self.dry_scratch.clear();
        self.nvme_kv.reset();
        for r in &self.recurrent {
            r.clear();
        }
        for pass in &self.lt2_recurrent {
            for r in pass {
                r.clear();
            }
        }
    }

    /// Async twin: awaits the copy batch instead of blocking the worker thread.
    /// The disk persist is queued only after completion (its writer reads the buffers).
    pub(super) async fn save_prefix_checkpoint_async(
        &mut self,
        prefix_tokens: &[u32],
        pinned_system: bool,
    ) -> crate::Result<()> {
        if let Some(mut prep) = self.save_checkpoint_prep(prefix_tokens, pinned_system)? {
            if let Some(batch) = prep.batch.take() {
                batch.commit_and_await().await?;
            }
            self.finish_save_checkpoint(prep);
        }
        Ok(())
    }

    fn finish_save_checkpoint(&mut self, prep: CheckpointPrep) {
        self.prefix_cache.push(PrefixCheckpoint {
            tokens: prep.tokens,
            rope_delta: prep.rope_delta,
            recurrent: prep.recurrent,
            attn_kv: prep.attn_kv,
            mtp_kv: prep.mtp_kv,
            mtp_h_last: prep.mtp_h_last,
            last_used_tick: prep.last_used_tick,
            pinned_system: prep.pinned_system,
        });
        self.persist_checkpoint(self.prefix_cache.len() - 1);
    }

    fn save_checkpoint_prep(
        &mut self,
        prefix_tokens: &[u32],
        pinned_system: bool,
    ) -> crate::Result<Option<CheckpointPrep>> {
        let prefix_len = prefix_tokens.len();
        if self.loop_depth > 1
            || self.nvme_kv.has_spilled()
            || prefix_len < 8
            || prefix_len != self.position
            || self.rope_delta != 0
        {
            return Ok(None);
        }
        self.cache_tick += 1;
        let tick = self.cache_tick;
        if let Some(idx) = self
            .prefix_cache
            .iter()
            .position(|ckpt| ckpt.tokens == prefix_tokens)
        {
            let existing = &mut self.prefix_cache[idx];
            existing.last_used_tick = tick;
            existing.pinned_system |= pinned_system;
            self.persist_checkpoint(idx);
            return Ok(None);
        }
        if !self.make_room_for_checkpoint(self.checkpoint_bytes(prefix_len)) {
            return Ok(None);
        }
        let dev = self.ctx.device();
        let state_bytes = (GDN_HEADS * GDN_DIM * GDN_DIM) as usize * 4;
        let hist_bytes = (CONV_CHANNELS as usize) * 3 * 4;
        let attn_bytes = prefix_len * self.kv_format.token_bytes();

        let mut rec_bufs = Vec::with_capacity(self.recurrent.len());
        for _ in &self.recurrent {
            rec_bufs.push((
                MetalBuffer::empty(dev, state_bytes)?,
                MetalBuffer::empty(dev, hist_bytes)?,
            ));
        }
        let mut attn_bufs = Vec::with_capacity(self.attention_caches.len());
        for _ in &self.attention_caches {
            attn_bufs.push((
                MetalBuffer::empty(dev, attn_bytes)?,
                MetalBuffer::empty(dev, attn_bytes)?,
            ));
        }

        let mut batch = CommandBatch::new(&self.ctx)?;
        let mut copies = Vec::with_capacity(48);
        for (rstate, (dst_s, dst_h)) in self.recurrent.iter().zip(&rec_bufs) {
            copies.push(BufferCopyRequest {
                source: &rstate.state,
                source_offset: 0,
                destination: dst_s,
                destination_offset: 0,
                size: state_bytes,
            });
            copies.push(BufferCopyRequest {
                source: &rstate.history,
                source_offset: 0,
                destination: dst_h,
                destination_offset: 0,
                size: hist_bytes,
            });
        }
        for (acache, (dst_k, dst_v)) in self.attention_caches.iter().zip(&attn_bufs) {
            copies.push(BufferCopyRequest {
                source: &acache.k_cache,
                source_offset: 0,
                destination: dst_k,
                destination_offset: 0,
                size: attn_bytes,
            });
            copies.push(BufferCopyRequest {
                source: &acache.v_cache,
                source_offset: 0,
                destination: dst_v,
                destination_offset: 0,
                size: attn_bytes,
            });
        }
        let (mtp_kv_bufs, mtp_h_last_buf) = if let Some(mtp_cache) = &self.mtp_kv
            && self.mtp_pos >= prefix_len.saturating_sub(1)
            && prefix_len >= 2
        {
            let mtp_bytes = (prefix_len - 1) * self.kv_format.token_bytes();
            let mk = MetalBuffer::empty(dev, mtp_bytes)?;
            let mv = MetalBuffer::empty(dev, mtp_bytes)?;
            let mh = MetalBuffer::empty(dev, WIDTH * 4)?;
            (Some((mtp_cache, mk, mv, mtp_bytes)), Some(mh))
        } else {
            (None, None)
        };
        if let (Some((mtp_cache, mk, mv, mtp_bytes)), Some(mh)) = (&mtp_kv_bufs, &mtp_h_last_buf) {
            copies.push(BufferCopyRequest {
                source: &mtp_cache.k_cache,
                source_offset: 0,
                destination: mk,
                destination_offset: 0,
                size: *mtp_bytes,
            });
            copies.push(BufferCopyRequest {
                source: &mtp_cache.v_cache,
                source_offset: 0,
                destination: mv,
                destination_offset: 0,
                size: *mtp_bytes,
            });
            copies.push(BufferCopyRequest {
                source: &self.mtp_h_buf,
                source_offset: 0,
                destination: mh,
                destination_offset: 0,
                size: WIDTH * 4,
            });
        }
        batch.blit_buffer_copies(copies)?;
        Ok(Some(CheckpointPrep {
            batch: Some(batch),
            tokens: prefix_tokens.to_vec(),
            rope_delta: self.rope_delta,
            recurrent: rec_bufs,
            attn_kv: attn_bufs,
            mtp_kv: mtp_kv_bufs.map(|(_, mk, mv, _)| (mk, mv)),
            mtp_h_last: mtp_h_last_buf,
            last_used_tick: tick,
            pinned_system,
        }))
    }

    /// Evict the least valuable in-memory checkpoints until one more of `incoming` bytes fits;
    /// `false` (nothing evicted) when it never can.
    pub(super) fn make_room_for_checkpoint(&mut self, incoming: u64) -> bool {
        let cap = self.profile.budget_bytes / 4;
        if incoming > cap {
            return false;
        }
        let mut total: u64 = self
            .prefix_cache
            .iter()
            .map(|c| self.checkpoint_bytes(c.tokens.len()))
            .sum();
        while (self.prefix_cache.len() >= self.profile.prefix_checkpoints || total + incoming > cap)
            && let Some((evict_idx, _)) = self
                .prefix_cache
                .iter()
                .enumerate()
                .min_by_key(|(_, ckpt)| (ckpt.pinned_system, ckpt.last_used_tick))
        {
            total -= self.checkpoint_bytes(self.prefix_cache[evict_idx].tokens.len());
            self.prefix_cache.swap_remove(evict_idx);
        }
        true
    }

    pub(super) fn checkpoint_bytes(&self, prefix_len: usize) -> u64 {
        self.checkpoint_section_lens(prefix_len)
            .iter()
            .sum::<usize>() as u64
    }

    /// Bytes of each checkpoint section for a `prefix_len` prefix, in `PrefixCheckpoint` order:
    /// (state, history) per GDN layer, (K, V) per attention layer, and optional MTP `(K, V, h_last)`.
    pub(super) fn checkpoint_section_lens(&self, prefix_len: usize) -> Vec<usize> {
        let state_bytes = (GDN_HEADS * GDN_DIM * GDN_DIM) as usize * 4;
        let hist_bytes = (CONV_CHANNELS as usize) * 3 * 4;
        let attn_bytes = prefix_len * self.kv_format.token_bytes();
        let mut lens = Vec::with_capacity(51);
        for _ in &self.recurrent {
            lens.extend([state_bytes, hist_bytes]);
        }
        for _ in &self.attention_caches {
            lens.extend([attn_bytes, attn_bytes]);
        }
        if self.mtp.is_some() && prefix_len >= 2 {
            let mtp_bytes = (prefix_len - 1) * self.kv_format.token_bytes();
            lens.extend([mtp_bytes, mtp_bytes, WIDTH * 4]);
        }
        lens
    }

    /// Queue checkpoint `idx` for the on-disk cache (or mark its file used).
    pub(super) fn persist_checkpoint(&self, idx: usize) {
        let (Some(disk), Some(ckpt)) = (&self.disk_cache, self.prefix_cache.get(idx)) else {
            return;
        };
        let mut raw_bufs: Vec<&MetalBuffer> = ckpt
            .recurrent
            .iter()
            .chain(&ckpt.attn_kv)
            .flat_map(|(a, b)| [a, b])
            .collect();
        if self.mtp.is_some() && ckpt.tokens.len() >= 2 {
            let (Some((mk, mv)), Some(mh)) = (&ckpt.mtp_kv, &ckpt.mtp_h_last) else {
                eprintln!(
                    "warning: prompt-cache persist skipped for checkpoint {idx}: MTP KV buffers missing"
                );
                return;
            };
            raw_bufs.extend([mk, mv, mh]);
        }
        let section_lens = self.checkpoint_section_lens(ckpt.tokens.len());
        if raw_bufs.len() != section_lens.len() {
            eprintln!(
                "warning: prompt-cache persist skipped for checkpoint {idx}: {} in-memory buffers vs {} checkpoint sections",
                raw_bufs.len(),
                section_lens.len()
            );
            return;
        }
        let buffers = raw_bufs
            .into_iter()
            .zip(section_lens)
            .map(|(buffer, len)| (buffer.clone(), len))
            .collect();
        disk.persist(
            &ckpt.tokens,
            ckpt.rope_delta,
            0,
            ckpt.pinned_system,
            buffers,
        );
    }

    /// Async twin: awaits both restore batches instead of blocking the worker thread.
    pub(super) async fn restore_or_advance_prefix_async(
        &mut self,
        prompt_ids: &[u32],
    ) -> crate::Result<usize> {
        match self.restore_prep(prompt_ids)? {
            RestorePrep::Ready(reused) => Ok(reused),
            RestorePrep::Restored(mut prep) => {
                if let Some(batch) = prep.batch.take()
                    && let Err(e) = batch.commit_and_await().await
                {
                    return Err(self.restore_failed(prep.ckpt_idx, e));
                }
                self.apply_restore_state(&prep);
                if let Some(mtp_batch) = prep.mtp_batch.take() {
                    mtp_batch.commit_and_await().await?;
                    self.mtp_pos = prep.matched;
                }
                Ok(prep.matched)
            }
        }
    }

    pub(super) fn restore_failed(&mut self, ckpt_idx: usize, e: yowie_metal::Error) -> Error {
        self.reset();
        self.prefix_cache.swap_remove(ckpt_idx);
        e.into()
    }

    fn apply_restore_state(&mut self, prep: &RestoreBatch) {
        self.position = prep.matched;
        self.mtp_pos = prep.restored_mtp_len;
        self.hot_base_pos = 0;
        self.rope_delta = prep.rope_delta;
        self.active_tokens.clone_from(&prep.tokens);
        self.recent_token_counts.clear();
        self.dry_scratch.clear();
    }

    fn restore_prep(&mut self, prompt_ids: &[u32]) -> crate::Result<RestorePrep> {
        if prompt_ids.len() <= 1 || self.loop_depth > 1 || self.nvme_kv.has_spilled() {
            self.reset();
            return Ok(RestorePrep::Ready(0));
        }
        let max_reusable = prompt_ids.len() - 1;
        let resident_lcp = self
            .active_tokens
            .iter()
            .zip(prompt_ids)
            .take_while(|(a, b)| a == b)
            .count()
            .min(max_reusable);
        let mut best_ckpt_idx = self
            .prefix_cache
            .iter()
            .enumerate()
            .filter(|(_, ckpt)| {
                ckpt.tokens.len() <= max_reusable
                    && ckpt.tokens.len() <= self.profile.hot_kv_capacity
                    && prompt_ids.starts_with(&ckpt.tokens)
            })
            .max_by_key(|(_, ckpt)| ckpt.tokens.len())
            .map(|(idx, _)| idx);
        let mut best_ckpt_len = best_ckpt_idx.map_or(0, |idx| self.prefix_cache[idx].tokens.len());
        let resident_usable =
            resident_lcp == self.position && self.position > 0 && self.rope_delta == 0;

        // A longer prefix on disk is mapped zero-copy and joins the in-memory checkpoints.
        // (The map is mmap + header validation only; buffers wrap the mapping zero-copy.)
        if let Some(disk) = &self.disk_cache
            && let Some(loaded) = disk.load(
                &self.ctx,
                prompt_ids,
                max_reusable,
                best_ckpt_len.max(if resident_usable { resident_lcp } else { 0 }),
                |len| self.checkpoint_section_lens(len),
            )
            && loaded.header.tokens.len() <= self.profile.hot_kv_capacity
            && self.make_room_for_checkpoint(self.checkpoint_bytes(loaded.header.tokens.len()))
        {
            let mut buffers = loaded.buffers.into_iter();
            let (recurrent, attn_kv) = {
                let mut pairs = std::iter::from_fn(|| Some((buffers.next()?, buffers.next()?)));
                let recurrent = pairs.by_ref().take(self.recurrent.len()).collect();
                let attn_kv = pairs.by_ref().take(self.attention_caches.len()).collect();
                (recurrent, attn_kv)
            };
            let (mtp_kv, mtp_h_last) = if self.mtp.is_some() && loaded.header.tokens.len() >= 2 {
                match (buffers.next(), buffers.next(), buffers.next()) {
                    (Some(mk), Some(mv), Some(mh)) => (Some((mk, mv)), Some(mh)),
                    _ => (None, None),
                }
            } else {
                (None, None)
            };
            best_ckpt_len = loaded.header.tokens.len();
            self.prefix_cache.push(PrefixCheckpoint {
                tokens: loaded.header.tokens,
                rope_delta: loaded.header.rope_delta,
                recurrent,
                attn_kv,
                mtp_kv,
                mtp_h_last,
                last_used_tick: self.cache_tick,
                pinned_system: loaded.header.pinned,
            });
            best_ckpt_idx = Some(self.prefix_cache.len() - 1);
        }

        if resident_usable && best_ckpt_len <= resident_lcp {
            self.active_tokens.truncate(resident_lcp);
            return Ok(RestorePrep::Ready(resident_lcp));
        }

        if let Some(ckpt_idx) = best_ckpt_idx {
            let matched = self.prefix_cache[ckpt_idx].tokens.len();
            self.ensure_kv_capacity(matched)?;
            self.cache_tick += 1;
            self.prefix_cache[ckpt_idx].last_used_tick = self.cache_tick;
            if let Some(disk) = &self.disk_cache {
                disk.touch(&self.prefix_cache[ckpt_idx].tokens);
            }
            let ckpt = &self.prefix_cache[ckpt_idx];
            let state_bytes = (GDN_HEADS * GDN_DIM * GDN_DIM) as usize * 4;
            let hist_bytes = (CONV_CHANNELS as usize) * 3 * 4;
            let attn_bytes = matched * self.kv_format.token_bytes();

            let mut batch = CommandBatch::new(&self.ctx)?;
            let mut copies = Vec::with_capacity(48);
            for (rstate, (src_s, src_h)) in self.recurrent.iter().zip(&ckpt.recurrent) {
                copies.push(BufferCopyRequest {
                    source: src_s,
                    source_offset: 0,
                    destination: &rstate.state,
                    destination_offset: 0,
                    size: state_bytes,
                });
                copies.push(BufferCopyRequest {
                    source: src_h,
                    source_offset: 0,
                    destination: &rstate.history,
                    destination_offset: 0,
                    size: hist_bytes,
                });
            }
            if resident_lcp < matched {
                for (acache, (src_k, src_v)) in self.attention_caches.iter().zip(&ckpt.attn_kv) {
                    copies.push(BufferCopyRequest {
                        source: src_k,
                        source_offset: 0,
                        destination: &acache.k_cache,
                        destination_offset: 0,
                        size: attn_bytes,
                    });
                    copies.push(BufferCopyRequest {
                        source: src_v,
                        source_offset: 0,
                        destination: &acache.v_cache,
                        destination_offset: 0,
                        size: attn_bytes,
                    });
                }
            }
            let restored_mtp_len = if let (Some(dst_mtp), Some((src_mk, src_mv)), Some(src_mh)) =
                (&self.mtp_kv, &ckpt.mtp_kv, &ckpt.mtp_h_last)
                && matched >= 2
            {
                let mtp_bytes = (matched - 1) * self.kv_format.token_bytes();
                copies.push(BufferCopyRequest {
                    source: src_mk,
                    source_offset: 0,
                    destination: &dst_mtp.k_cache,
                    destination_offset: 0,
                    size: mtp_bytes,
                });
                copies.push(BufferCopyRequest {
                    source: src_mv,
                    source_offset: 0,
                    destination: &dst_mtp.v_cache,
                    destination_offset: 0,
                    size: mtp_bytes,
                });
                copies.push(BufferCopyRequest {
                    source: src_mh,
                    source_offset: 0,
                    destination: &self.mtp_h_buf,
                    destination_offset: 0,
                    size: WIDTH * 4,
                });
                matched - 1
            } else {
                0
            };
            if let Err(e) = batch.blit_buffer_copies(copies) {
                return Err(self.restore_failed(ckpt_idx, e));
            }
            let rope_delta = ckpt.rope_delta;
            let restored_tokens = ckpt.tokens.clone();
            let mtp_batch =
                if restored_mtp_len == matched.saturating_sub(1) && matched < prompt_ids.len() {
                    let mut mtp_batch = CommandBatch::new(&self.ctx)?;
                    let h_buf = self.mtp_h_buf.clone();
                    self.encode_mtp_step(
                        &mut mtp_batch,
                        &[prompt_ids[matched]],
                        None,
                        (&h_buf, 0),
                        restored_mtp_len,
                        false,
                        0,
                    )?;
                    Some(mtp_batch)
                } else {
                    None
                };
            return Ok(RestorePrep::Restored(Box::new(RestoreBatch {
                batch: Some(batch),
                mtp_batch,
                ckpt_idx,
                matched,
                restored_mtp_len,
                rope_delta,
                tokens: restored_tokens,
            })));
        }

        self.reset();
        Ok(RestorePrep::Ready(0))
    }
}
