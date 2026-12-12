//! GPU-resident top-k and greedy argmax selection (`shaders/sampling.metal`).

use bytemuck::{Pod, Zeroable};
use objc2_metal::MTLSize;

use crate::Error;
use crate::batch::{CommandBatch, ComputeEncoder};
use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::shaders::{Pipeline, ShaderLibrary};

pub const MAX_TOP_K: usize = 100;

#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
#[repr(C)]
pub struct TopKCandidate {
    pub token_id: u32,
    pub logit: f32,
}

#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
    /// `best_id == u32::MAX` iff every logit in the row was non-finite; callers must
    /// treat that sentinel (and any `nonfinite != 0` row) as an error, never a token.
#[repr(C)]
pub struct GreedyRowResult {
    pub best_id: u32,
    pub best_logit: f32,
    pub nonfinite: u32,
    pub second_logit: f32,
}

pub struct SamplingKernels {
    topk_partial: Pipeline,
    topk_final: Pipeline,
    greedy_partial: Pipeline,
    greedy_final: Pipeline,
    rep_penalty: Pipeline,
    sample: Pipeline,
    topk_partials: MetalBuffer,
    topk_out: MetalBuffer,
    greedy_partials: MetalBuffer,
    greedy_out: MetalBuffer,
    sampled_ids: MetalBuffer,
    sample_feedback: MetalBuffer,
    rep_ids: MetalBuffer,
    max_vocab: usize,
    max_rows: usize,
}

fn bind(encoder: &ComputeEncoder, buffer: &MetalBuffer, offset: usize, index: usize) {
    encoder.bind(buffer, offset, index);
}

fn set_val<T: Copy>(encoder: &ComputeEncoder, value: &T, index: usize) {
    encoder.set_val(value, index);
}

impl SamplingKernels {
    pub fn new(
        ctx: &MetalContext,
        shaders: &ShaderLibrary,
        max_vocab: usize,
        max_rows: usize,
    ) -> crate::Result<Self> {
        let make = |name: &str| shaders.pipeline(name);
        let topk_groups = max_vocab.div_ceil(4096);
        let greedy_groups = max_vocab.div_ceil(1024);
        Ok(Self {
            topk_partial: make("topk_rows_partial")?,
            topk_final: make("topk_rows_final")?,
            greedy_partial: make("greedy_rows_partial")?,
            greedy_final: make("greedy_rows_final")?,
            rep_penalty: make("apply_repetition_penalty")?,
            sample: make("sample_rows")?,
            topk_partials: MetalBuffer::empty(
                ctx.device(),
                max_rows * topk_groups * MAX_TOP_K * size_of::<TopKCandidate>(),
            )?,
            topk_out: MetalBuffer::empty(
                ctx.device(),
                max_rows * MAX_TOP_K * size_of::<TopKCandidate>(),
            )?,
            greedy_partials: MetalBuffer::empty(
                ctx.device(),
                max_rows * greedy_groups * size_of::<GreedyRowResult>(),
            )?,
            greedy_out: MetalBuffer::empty(ctx.device(), max_rows * size_of::<GreedyRowResult>())?,
            sampled_ids: MetalBuffer::empty(ctx.device(), max_rows * size_of::<u32>())?,
            sample_feedback: MetalBuffer::empty(ctx.device(), size_of::<u32>())?,
            rep_ids: MetalBuffer::empty(ctx.device(), 4096 * size_of::<[u32; 2]>())?,
            max_vocab,
            max_rows,
        })
    }

    #[expect(unsafe_code)]
    /// Copy+sort `history_counts` into the rep buffer once; returns the entry count when a
    /// penalty bundle is active. Multi-row callers (MTP chain) prepare once and reuse the
    /// sorted buffer for every row instead of re-copying/re-sorting per row.
    pub fn prepare_repetition_penalty(
        &mut self,
        history_counts: &[[u32; 2]],
        penalty: f32,
        frequency_penalty: f32,
        presence_penalty: f32,
    ) -> Option<usize> {
        if history_counts.is_empty()
            || ((penalty - 1.0).abs() <= 1e-4
                && frequency_penalty.abs() <= 1e-5
                && presence_penalty.abs() <= 1e-5)
        {
            return None;
        }
        let len = history_counts.len().min(4096);
        unsafe {
            let dst = &mut self.rep_ids.as_mut_slice::<[u32; 2]>()[..len];
            dst.copy_from_slice(&history_counts[..len]);
            // One kernel thread applies each token's run; the all-rows (`0xFF`) entry goes first.
            dst.sort_unstable_by_key(|&[tagged, _]| {
                (tagged & 0x00FF_FFFF, tagged >> 24 != 0xFF, tagged)
            });
        }
        Some(len)
    }

    /// Dispatch the rep-penalty kernel over a buffer prepared by
    /// `prepare_repetition_penalty` (`len` from that call).
    pub fn encode_repetition_penalty_prepped(
        &mut self,
        batch: &mut CommandBatch,
        logits: &MetalBuffer,
        logits_offset: usize,
        len: usize,
        vocab: usize,
        rows: usize,
        penalty: f32,
        frequency_penalty: f32,
        presence_penalty: f32,
    ) {
        let len_u32 = len as u32;
        let vocab_u32 = vocab as u32;
        let rows_u32 = rows as u32;
        let global_freq = if (penalty - 1.0).abs() > 1e-4 {
            frequency_penalty
        } else {
            0.0
        };
        let penalties = [penalty, frequency_penalty, presence_penalty, global_freq];
        let enc = batch.encoder();
        enc.set_pipeline(&self.rep_penalty);
        bind(enc, logits, logits_offset, 0);
        bind(enc, &self.rep_ids, 0, 1);
        set_val(enc, &len_u32, 2);
        set_val(enc, &vocab_u32, 3);
        set_val(enc, &rows_u32, 4);
        set_val(enc, &penalties, 5);
        enc.dispatch_threadgroups(
            MTLSize {
                width: len.div_ceil(256),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        batch.record_dispatch();
    }

    pub fn encode_repetition_penalty(
        &mut self,
        batch: &mut CommandBatch,
        logits: &MetalBuffer,
        logits_offset: usize,
        history_counts: &[[u32; 2]],
        vocab: usize,
        rows: usize,
        penalty: f32,
        frequency_penalty: f32,
        presence_penalty: f32,
    ) {
        if let Some(len) = self.prepare_repetition_penalty(
            history_counts,
            penalty,
            frequency_penalty,
            presence_penalty,
        ) {
            self.encode_repetition_penalty_prepped(
                batch,
                logits,
                logits_offset,
                len,
                vocab,
                rows,
                penalty,
                frequency_penalty,
                presence_penalty,
            );
        }
    }

    pub fn encode_greedy_rows(
        &self,
        batch: &mut CommandBatch,
        logits: &MetalBuffer,
        logits_offset: usize,
        vocab: usize,
        rows: usize,
    ) -> crate::Result<()> {
        if rows == 0 || rows > self.max_rows || vocab == 0 || vocab > self.max_vocab {
            return Err(Error::InvalidArgument("greedy_rows out of bounds".into()));
        }
        let groups = vocab.div_ceil(1024);
        let vocab_u32 = vocab as u32;
        let enc = batch.encoder();
        enc.set_pipeline(&self.greedy_partial);
        bind(enc, logits, logits_offset, 0);
        bind(enc, &self.greedy_partials, 0, 1);
        set_val(enc, &vocab_u32, 2);
        enc.dispatch_threadgroups(
            MTLSize {
                width: groups,
                height: rows,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        batch.record_dispatch();

        let groups_u32 = groups as u32;
        let enc = batch.encoder();
        enc.set_pipeline(&self.greedy_final);
        bind(enc, &self.greedy_partials, 0, 0);
        bind(enc, &self.greedy_out, 0, 1);
        set_val(enc, &groups_u32, 2);
        enc.dispatch_threadgroups(
            MTLSize {
                width: rows,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        batch.record_dispatch();
        Ok(())
    }

    #[must_use]
    #[expect(unsafe_code)]
    pub fn read_greedy_rows(&self, rows: usize) -> Vec<GreedyRowResult> {
        let slice = unsafe { self.greedy_out.as_slice::<GreedyRowResult>() };
        slice[..rows].to_vec()
    }

    /// Row 0 of the greedy output without the Vec the multi-row read builds — the plain
    /// single-token decode path calls this once per generated token.
    #[must_use]
    #[expect(unsafe_code)]
    pub fn read_greedy_row0(&self) -> GreedyRowResult {
        let slice = unsafe { self.greedy_out.as_slice::<GreedyRowResult>() };
        slice[0]
    }

    /// The greedy output buffer itself, for kernels that consume the previous row's `best_id`
    /// in-device (MTP draft chaining reads row 0 as a raw `u32` token id).
    #[must_use]
    pub const fn greedy_ids_buffer(&self) -> &MetalBuffer {
        &self.greedy_out
    }


    pub fn encode_topk_rows(
        &self,
        batch: &mut CommandBatch,
        logits: &MetalBuffer,
        logits_offset: usize,
        vocab: usize,
        rows: usize,
        k: usize,
    ) -> crate::Result<()> {
        if rows == 0 || rows > self.max_rows || vocab == 0 || vocab > self.max_vocab {
            return Err(Error::InvalidArgument("topk_rows out of bounds".into()));
        }
        let k = k.clamp(1, MAX_TOP_K);
        let groups = vocab.div_ceil(4096);
        let (vocab_u32, k_u32) = (vocab as u32, k as u32);
        let enc = batch.encoder();
        enc.set_pipeline(&self.topk_partial);
        bind(enc, logits, logits_offset, 0);
        bind(enc, &self.topk_partials, 0, 1);
        set_val(enc, &vocab_u32, 2);
        set_val(enc, &k_u32, 3);
        set_val(enc, &vocab_u32, 4);
        enc.dispatch_threadgroups(
            MTLSize {
                width: groups,
                height: rows,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        batch.record_dispatch();

        let groups_u32 = groups as u32;
        let enc = batch.encoder();
        enc.set_pipeline(&self.topk_final);
        bind(enc, &self.topk_partials, 0, 0);
        bind(enc, &self.topk_out, 0, 1);
        set_val(enc, &groups_u32, 2);
        set_val(enc, &k_u32, 3);
        enc.dispatch_threadgroups(
            MTLSize {
                width: rows,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        batch.record_dispatch();
        Ok(())
    }

    #[must_use]
    #[expect(unsafe_code)]
    pub fn read_topk_row(&self, row: usize, k: usize) -> &[TopKCandidate] {
        let k = k.clamp(1, MAX_TOP_K);
        let base = row * MAX_TOP_K;
        let slice = unsafe { self.topk_out.as_slice::<TopKCandidate>() };
        &slice[base..base + k]
    }

    /// Stochastically sample one token per row from that row's top-k candidates in `topk_out`
    /// (written by the immediately preceding `encode_topk_rows` dispatch). Mirrors the CPU
    /// `distribution()` transforms so chained drafts are drawn from the verifier's q.
    /// `out_offset` shifts the per-row output records (chained drafts record row `j` at index
    /// `j`); row 0's chosen id is additionally mirrored into `sample_feedback` for the next
    /// chain step's embed gather.
    #[expect(clippy::too_many_arguments)]
    pub fn encode_sample_rows(
        &self,
        batch: &mut CommandBatch,
        rows: usize,
        k: usize,
        inv_temp: f32,
        top_p: f32,
        min_p: f32,
        seed: u32,
        out_offset: usize,
    ) -> crate::Result<()> {
        if rows == 0 || rows > self.max_rows {
            return Err(Error::InvalidArgument("sample_rows out of bounds".into()));
        }
        let (rows_u32, k_u32, seed_u32) = (rows as u32, k.clamp(1, MAX_TOP_K) as u32, seed);
        let enc = batch.encoder();
        enc.set_pipeline(&self.sample);
        bind(enc, &self.topk_out, 0, 0);
        bind(enc, &self.sampled_ids, out_offset, 1);
        set_val(enc, &rows_u32, 2);
        set_val(enc, &k_u32, 3);
        set_val(enc, &inv_temp, 4);
        set_val(enc, &top_p, 5);
        set_val(enc, &min_p, 6);
        set_val(enc, &seed_u32, 7);
        bind(enc, &self.sample_feedback, 0, 8);
        enc.dispatch_threadgroups(
            MTLSize {
                width: rows,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
        batch.record_dispatch();
        Ok(())
    }

    #[must_use]
    #[expect(unsafe_code)]
    pub fn read_sampled_ids(&self, rows: usize) -> Vec<u32> {
        let slice = unsafe { self.sampled_ids.as_slice::<u32>() };
        slice[..rows].to_vec()
    }

    /// Row 0's sampled token, mirrored by every `encode_sample_rows` dispatch — the buffer a
    /// chained draft step gathers its input id from while earlier rows keep their own records.
    #[must_use]
    pub const fn sample_feedback_buffer(&self) -> &MetalBuffer {
        &self.sample_feedback
    }
}
