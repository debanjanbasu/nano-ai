use super::{
    AneState, AttentionWorkspace, CONV_CHANNELS, DiskCache, Error, FFN, FullAttentionCache,
    GDN_HEADS, GDN_OUT_WIDTH, INITIAL_KV_CAPACITY, KV_HEADS, KvFormat, LAYERS, LORA_MAX_RANK,
    LT2_MAX_EXTRA_PASSES, LayerWeights, LoraKernels, Lt2Weights, MAX_VERIFY_TOKENS, MTP_MAX_DRAFTS,
    MTP_VOCAB_SLICE, MappedArtifact, MemoryProfile, MetalBuffer, MetalContext, MtpWeights,
    YowieEngine, YowieOps, PRGRN_MAGIC, Path, ProjectionKernels, QSA_SUBBLOCKS_PER_PAGE,
    QsaNvmeKvStore, RecurrentState, SamplingKernels, ShaderLibrary, SignedHadamard512, Tokenizer,
    VOCAB, WIDTH, deterministic_signs, prompt_cache_key, thread, validate_tensor_shape,
};

impl YowieEngine {
    pub const DEFAULT_SYSTEM_PROMPT: &'static str = "You are a helpful assistant.";

    /// Open the single-file `Yowie-2B` artifact, sizing every buffer for this device's memory budget.
    /// Vision (`Region "vision"`) and System One / Embeddings (`Region "aux"`) remain unmapped until used.
    pub fn open(model_path: &Path) -> crate::Result<Self> {
        Self::open_with_profile(model_path, MemoryProfile::detect())
    }

    pub(crate) fn open_with_profile(
        model_path: &Path,
        profile: MemoryProfile,
    ) -> crate::Result<Self> {
        let model_path_buf = model_path.to_path_buf();
        let parent = model_path.parent();
        let tok_model_path = model_path_buf.clone();
        let tok_dir = parent.map(Path::to_path_buf);
        // Load embedded tokenizer from `yowie-2b.bin` (with sibling fallback) while Metal pipelines compile.
        let tokenizer_job = thread::spawn(move || -> crate::Result<Option<Tokenizer>> {
            if let Some(bytes) = MappedArtifact::read_embedded_tokenizer(&tok_model_path)? {
                return Ok(Some(Tokenizer::from_bytes(&bytes)?));
            }
            tok_dir.map_or(Ok(None), |dir| Tokenizer::load(&dir))
        });

        let ctx = MetalContext::new()?;
        let shaders = ShaderLibrary::new(ctx.device())?;
        let proj = ProjectionKernels::new(&shaders)?;
        let ops = YowieOps::new(&shaders)?;
        let sampling = SamplingKernels::new(&ctx, &shaders, VOCAB, MAX_VERIFY_TOKENS)?;
        let lora_kernels = LoraKernels::new(&shaders)?;
        let artifact = MappedArtifact::open_region(&ctx, model_path, PRGRN_MAGIC, "lm")?;
        let has_vision_region = MappedArtifact::has_region(model_path, "vision").unwrap_or(false);
        let has_aux_region = MappedArtifact::has_region(model_path, "aux").unwrap_or(false);

        let layers = (0..LAYERS)
            .map(|layer| LayerWeights::resolve(&artifact, layer))
            .collect::<crate::Result<Vec<_>>>()?;
        validate_tensor_shape(
            "model.language_model.embed_tokens.weight",
            artifact.descriptor("model.language_model.embed_tokens.weight")?,
            [VOCAB, WIDTH],
        )?;
        let embed = artifact.matrix_handle("model.language_model.embed_tokens.weight")?;
        // `Yowie-2B` ties `lm_head.weight` to `embed_tokens.weight`.
        let lm_head = artifact.matrix_handle("lm_head.weight").unwrap_or(embed);
        let final_norm = {
            let (_, off, elems) = artifact.f32_slice("model.language_model.norm.weight")?;
            if elems != WIDTH {
                return Err(Error::InvalidFormat(format!(
                    "tensor model.language_model.norm.weight has {elems} elements, expected {WIDTH}"
                )));
            }
            off
        };
        let lt2 = Lt2Weights::try_resolve(&artifact);
        let mtp = MtpWeights::try_resolve(&artifact);
        let loop_depth = if lt2.is_some() { 3 } else { 1 };
        let tokenizer = tokenizer_job
            .join()
            .map_err(|_| Error::Tokenizer("tokenizer loader thread panicked".into()))??;

        let rot512_2048 = SignedHadamard512::new(&ctx, &deterministic_signs(WIDTH))?;

        let dev = ctx.device();
        let kv_format = if profile.kv_bits == 4 {
            KvFormat::Q4
        } else {
            KvFormat::Q8
        };

        let mut recurrent = Vec::with_capacity(18);
        for _ in 0..18 {
            recurrent.push(RecurrentState::new(&ctx)?);
        }

        let init_cap = INITIAL_KV_CAPACITY.min(profile.hot_kv_capacity);
        let kv_bytes = init_cap * kv_format.token_bytes();
        let mut attention_caches = Vec::with_capacity(6);
        for _ in 0..6 {
            attention_caches.push(FullAttentionCache {
                k_cache: MetalBuffer::empty(dev, kv_bytes)?,
                v_cache: MetalBuffer::empty(dev, kv_bytes)?,
            });
        }
        let mtp_kv = if mtp.is_some() {
            Some(FullAttentionCache {
                k_cache: MetalBuffer::empty(dev, kv_bytes)?,
                v_cache: MetalBuffer::empty(dev, kv_bytes)?,
            })
        } else {
            None
        };

        let m = profile.prefill_rows;
        let (lt2_recurrent, lt2_attention, lt2_h_pre, lt2_mid, lt2_halt_out) =
            if let Some(lt2_w) = lt2 {
                let mut lrec = Vec::with_capacity(LT2_MAX_EXTRA_PASSES);
                let mut lattn = Vec::with_capacity(LT2_MAX_EXTRA_PASSES);
                for _ in 0..LT2_MAX_EXTRA_PASSES {
                    let mut recs = Vec::with_capacity(9);
                    for _ in 0..9 {
                        recs.push(RecurrentState::new(&ctx)?);
                    }
                    let mut attns = Vec::with_capacity(3);
                    for _ in 0..3 {
                        attns.push(FullAttentionCache {
                            k_cache: MetalBuffer::empty(dev, kv_bytes)?,
                            v_cache: MetalBuffer::empty(dev, kv_bytes)?,
                        });
                    }
                    lrec.push(recs);
                    lattn.push(attns);
                }
                (
                    lrec,
                    lattn,
                    Some(MetalBuffer::empty(dev, m * WIDTH * 4)?),
                    Some(MetalBuffer::empty(dev, m * lt2_w.rank.max(256) * 4)?),
                    Some(MetalBuffer::empty(dev, 4)?),
                )
            } else {
                (Vec::new(), Vec::new(), None, None, None)
            };

        let nvme_layers = 6 + if lt2.is_some() {
            3 * LT2_MAX_EXTRA_PASSES
        } else {
            0
        };
        let nvme_kv = QsaNvmeKvStore::new(
            &ctx,
            nvme_layers,
            KvFormat::Q4,
            profile.hot_kv_capacity as u32,
            parent,
        )?;
        let centroid_i8 =
            MetalBuffer::empty(dev, QSA_SUBBLOCKS_PER_PAGE * (KV_HEADS as usize) * 256)?;
        let centroid_scales =
            MetalBuffer::empty(dev, QSA_SUBBLOCKS_PER_PAGE * (KV_HEADS as usize) * 4)?;

        // 2048 partial rows (16.9 MiB, independent of context) let a 512-row prefill split 4 ways
        // and an 8-row verify 256 ways over a long prefix. `encode_forward_step` rejects blocks
        // wider than `m`; the only other attention call uses one row, so `tokens <= workspace.rows`.
        let workspace = AttentionWorkspace::new(&ctx, m.max(2048) as u32)?;
        let rope_rows_buf = MetalBuffer::empty(dev, m * 16)?;
        let token_ids_buf = MetalBuffer::empty(dev, m * 4)?;
        let hidden = MetalBuffer::empty(dev, m * WIDTH * 4)?;
        let hidden_alt = MetalBuffer::empty(dev, m * WIDTH * 4)?;
        let normed = MetalBuffer::empty(dev, m * WIDTH * 4)?;
        let rotated_width = MetalBuffer::empty(dev, m * WIDTH * 4)?;
        let branch = MetalBuffer::empty(dev, m * WIDTH * 4)?;
        let qkv = MetalBuffer::empty(dev, m * CONV_CHANNELS as usize * 4)?;
        let convolved = MetalBuffer::empty(dev, m * CONV_CHANNELS as usize * 4)?;
        let gdn_gate = MetalBuffer::empty(dev, m * GDN_OUT_WIDTH as usize * 4)?;
        let alpha = MetalBuffer::empty(dev, m * GDN_HEADS as usize * 4)?;
        let raw_beta = MetalBuffer::empty(dev, m * GDN_HEADS as usize * 4)?;
        let decay = MetalBuffer::empty(dev, m * GDN_HEADS as usize * 4)?;
        let beta = MetalBuffer::empty(dev, m * GDN_HEADS as usize * 4)?;
        let gdn_out = MetalBuffer::empty(dev, m * GDN_OUT_WIDTH as usize * 4)?;
        let attn_qg = MetalBuffer::empty(dev, m * 4096 * 4)?;
        let attn_k = MetalBuffer::empty(dev, m * 512 * 4)?;
        let attn_v = MetalBuffer::empty(dev, m * 512 * 4)?;
        let attn_q = MetalBuffer::empty(dev, m * 2048 * 4)?;
        let attn_gate = MetalBuffer::empty(dev, m * 2048 * 4)?;
        let attn_out = MetalBuffer::empty(dev, m * 2048 * 4)?;
        let ffn_gate = MetalBuffer::empty(dev, m * FFN * 4)?;
        let ffn_up = MetalBuffer::empty(dev, m * FFN * 4)?;
        let ffn_prod = MetalBuffer::empty(dev, m * FFN * 4)?;
        let logits = MetalBuffer::empty(dev, MAX_VERIFY_TOKENS * VOCAB * 4)?;
        let lora_mid = MetalBuffer::empty(dev, m * (LORA_MAX_RANK as usize) * 4)?;
        let mtp_token_ids_buf = MetalBuffer::empty(dev, m * 4)?;
        let mtp_h_buf = MetalBuffer::empty(dev, (MAX_VERIFY_TOKENS + 1) * WIDTH * 4)?;
        // One compact logits row per draft-round row (row stride = the lm_head slice the MTP
        // scores), so a whole chain is sampled with a single multi-row greedy/top-k pass.
        let mtp_slice_vocab = (artifact.matrix_at(lm_head).0.rows() as usize).min(MTP_VOCAB_SLICE);
        let mtp_logits_buf = MetalBuffer::empty(dev, (MTP_MAX_DRAFTS + 1) * mtp_slice_vocab * 4)?;

        let disk_cache = parent
            .zip(prompt_cache_key(&artifact.header.payload_sha256))
            .and_then(|(dir, key)| {
                DiskCache::open(
                    &dir.join(".prompt-cache"),
                    key,
                    kv_format,
                    profile.prompt_cache_bytes,
                )
            });
        let ane = AneState::start();
        let engine = Self {
            model_path: model_path_buf,
            shaders,
            proj,
            ops,
            sampling,
            lora_kernels,
            vision: None,
            has_vision_region,
            aux: None,
            has_aux_region,
            lora_active: false,
            lora_mid,
            lt2,
            loop_depth,
            lt2_recurrent,
            lt2_attention,
            lt2_h_pre,
            lt2_mid,
            lt2_halt_out,
            mtp,
            mtp_kv,
            mtp_pos: 0,
            mtp_token_ids_buf,
            mtp_h_buf,
            mtp_logits_buf,
            ane,
            vision_ane: None,
            vision_ane_decision: None,
            rope_rows_buf,
            artifact,
            layers,
            embed,
            lm_head,
            final_norm,
            tokenizer,
            rot512_2048,
            kv_capacity: init_cap,
            profile,
            recurrent,
            attention_caches,
            workspace,
            nvme_kv,
            hot_base_pos: 0,
            sparse_kv: None,
            centroid_i8,
            centroid_scales,
            yarn_factor: 1.0,
            kv_format,
            position: 0,
            rope_delta: 0,
            token_ids_buf,
            hidden,
            hidden_alt,
            normed,
            rotated_width,
            branch,
            qkv,
            convolved,
            gdn_gate,
            alpha,
            raw_beta,
            decay,
            beta,
            gdn_out,
            attn_qg,
            attn_k,
            attn_v,
            attn_q,
            attn_gate,
            attn_out,
            ffn_gate,
            ffn_up,
            ffn_prod,
            logits,
            score_logits: None,
            ctx,
            rep_penalty: 1.0,
            presence_penalty: 0.0,
            recent_token_counts: Vec::new(),
            dry_scratch: Vec::new(),
            active_tokens: Vec::new(),
            prefix_cache: Vec::with_capacity(profile.prefix_checkpoints),
            cache_tick: 0,
            disk_cache,
            last_encode_ms: 0.0,
            last_dispatches: 0,
            last_cpu_ms: 0.0,
        };
        Ok(engine)
    }

    #[must_use]
    pub const fn loop_depth(&self) -> usize {
        self.loop_depth
    }

    #[must_use]
    pub const fn has_lt2(&self) -> bool {
        self.lt2.is_some()
    }

    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    #[must_use]
    pub const fn has_vision(&self) -> bool {
        self.has_vision_region || self.vision.is_some()
    }

    #[must_use]
    pub const fn vision_loaded(&self) -> bool {
        self.vision.is_some()
    }

    #[must_use]
    pub const fn nvme_spilled(&self) -> bool {
        self.nvme_kv.has_spilled()
    }

    #[must_use]
    pub const fn has_aux(&self) -> bool {
        self.has_aux_region || self.aux.is_some()
    }

    /// Switch the full-attention KV cache format (`KvFormat::Q8` or `KvFormat::Q4`) and clear prefix checkpoints.
    #[cfg(test)]
    pub(crate) fn set_kv_format(&mut self, format: KvFormat) {
        if format != self.kv_format
            && let Some(disk) = self.disk_cache.take()
        {
            self.disk_cache = disk.reopen(format);
        }
        self.kv_format = format;
        self.reallocate_kv_buffers();
        self.prefix_cache.clear();
        self.reset();
    }

    /// Reallocate the KV caches for the current format and capacity, dropping their contents.
    ///
    /// Each layer gets its own allocation, as it does at construction: `MetalBuffer` is
    /// handle-based, so handing the same buffer to two layers would make them overwrite each
    /// other's cache.
    ///
    /// If the allocation fails the old buffers stay in place, so the cache keeps its old size;
    /// the next `ensure_kv_capacity` then reallocates at the new format's size.
    pub(super) fn reallocate_kv_buffers(&mut self) {
        let bytes = self.kv_capacity * self.kv_format.token_bytes();
        let dev = self.ctx.device();
        let count = self.attention_caches.len()
            + self.lt2_attention.iter().map(Vec::len).sum::<usize>()
            + usize::from(self.mtp_kv.is_some());
        // Stage every allocation first: if one fails, all old buffers stay in place
        // instead of leaving a mix of old- and new-sized caches behind.
        let mut staged = Vec::with_capacity(count);
        for _ in 0..count {
            match (
                MetalBuffer::empty(dev, bytes),
                MetalBuffer::empty(dev, bytes),
            ) {
                (Ok(k), Ok(v)) => staged.push((k, v)),
                _ => return,
            }
        }
        let mut staged = staged.into_iter();
        let mut swap = |cache: &mut FullAttentionCache| {
            if let Some((k, v)) = staged.next() {
                cache.k_cache = k;
                cache.v_cache = v;
            }
        };
        for cache in &mut self.attention_caches {
            swap(cache);
        }
        for pass_caches in &mut self.lt2_attention {
            for cache in pass_caches {
                swap(cache);
            }
        }
        if let Some(cache) = &mut self.mtp_kv {
            swap(cache);
        }
    }

    /// The KV cache buffers and the capacity they are sized for, for tests that assert the
    /// buffers match the current KV format.
    #[cfg(test)]
    pub(crate) fn kv_cache_geometry(&self) -> (Vec<(usize, usize)>, usize) {
        (
            self.attention_caches
                .iter()
                .map(|c| (c.k_cache.length(), c.v_cache.length()))
                .collect(),
            self.kv_capacity,
        )
    }
}
