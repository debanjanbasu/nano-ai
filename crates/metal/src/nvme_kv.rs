#![allow(unsafe_code)]
//! Zero-overhead 1,048,576-token QSA (Query-Sparse Attention) NVMe-backed KV store for Yowie-2B.
//!
//! Each of the 6 full-attention layers (`layers % 4 == 3`) holds:
//! - Hot RAM ring buffer (e.g. `4096` slots on 4 GB iOS, `32768` slots on 16 GB+ macOS) in Metal
//!   `k_cache` / `v_cache` (Hadamard-256 rotated Q4: `288 B/tok/layer` = `1,728 B/tok` across 6 layers).
//! - Cold `NVMe` backing file (`F_NOCACHE` on macOS/iOS, `0 B` allocated on disk until the hot ring
//!   overflows!). For 1,048,576 tokens across all 6 full-attention layers, total `NVMe` footprint is
//!   only `1.70 GiB` (`16,384` pages × `64` tokens × `18,432` B/page × `6` layers).
//! - RAM-resident INT8 page K-centroids (`2` KV heads × `256` dims = `512 B` + `8 B` scales per
//!   64-token page = `50.4 MiB` across all 6 layers at full 1M context, allocated dynamically as
//!   pages are committed so short contexts use near-zero RAM!).
//! - Metal 3/4 `MTLIOCommandQueue` + `MTLIOFileHandle` DMA loader with an in-RAM LRU page cache
//!   and synchronous `pread` fallback when `MTLIOFileHandle` needs reopen after file extension.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSString, NSURL};
use objc2_metal::{
    MTLDevice as _, MTLIOCommandBuffer, MTLIOCommandQueue, MTLIOCommandQueueDescriptor,
    MTLIOCommandQueueType, MTLIOFileHandle, MTLIOPriority, MTLIOStatus,
};

use crate::Error;
use crate::buffer::MetalBuffer;
use crate::context::MetalContext;
use crate::ops::{KV_HEADS, KvFormat};

/// Tokens per QSA `NVMe` page (`36,864` bytes combined K+V, exact 4 KiB multiple for DMA).
pub const QSA_PAGE_TOKENS: u32 = 64;
/// Fine-grained sub-blocks per 64-token page (`4 × 16`-token centroids; max-pooled per page for
/// 4× sharper needle retrieval without fragmenting `NVMe` DMA transfers).
pub const QSA_SUBBLOCKS_PER_PAGE: usize = 4;
/// Tokens per fine-grained QSA sub-block (`QSA_PAGE_TOKENS / QSA_SUBBLOCKS_PER_PAGE = 16`).
pub const QSA_SUBBLOCK_TOKENS: u32 = QSA_PAGE_TOKENS / QSA_SUBBLOCKS_PER_PAGE as u32;
/// Default number of cold pages fetched into GPU working slots per decode step (`top_k * 64` tokens).
pub const QSA_DEFAULT_TOP_K_PAGES: usize = 32; // 2,048 sparse historical tokens (Yowie-2B QSA budget)
/// Number of initial attention-sink pages always pinned in the sparse working set.
pub const QSA_SINK_PAGES: usize = 2; // first 128 tokens

// Darwin `fcntl` constant for direct disk I/O bypassing unified buffer cache (`F_NOCACHE`).
const DARWIN_F_NOCACHE: i32 = 48;

unsafe extern "C" {
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
}

/// One 16-token sub-block INT8 key centroid (`2 KV heads × 256 dims`) + F32 scale per head.
#[derive(Clone)]
pub struct SubBlockCentroid {
    pub i8_vecs: [i8; (KV_HEADS as usize) * 256],
    pub scales: [f32; KV_HEADS as usize],
}

impl Default for SubBlockCentroid {
    fn default() -> Self {
        Self {
            i8_vecs: [0; (KV_HEADS as usize) * 256],
            scales: [0.0; KV_HEADS as usize],
        }
    }
}

/// Fine-grained INT8 key centroids for one 64-token `NVMe` page (`4 × 16`-token sub-blocks).
///
/// Scored by maximum sub-block dot product (`max_{b in 0..4} dot(q, sub[b])`) so localized needles
/// inside a 64-token page are never diluted by surrounding tokens.
#[derive(Clone)]
pub struct PageCentroid {
    pub blocks: [SubBlockCentroid; QSA_SUBBLOCKS_PER_PAGE],
}

impl Default for PageCentroid {
    fn default() -> Self {
        Self {
            blocks: std::array::from_fn(|_| SubBlockCentroid::default()),
        }
    }
}

/// Metadata for a cold page spilled to `NVMe` (one per `64`-token page per full-attention layer).
#[derive(Clone, Copy, Debug)]
pub struct SpilledPage {
    pub page_id: u32,
    pub file_offset: u64,
    pub valid_tokens: u32,
}

/// LRU host-cached copy of a cold page (avoids repeated `NVMe` reads when consecutive decode tokens
/// attend to the same historical needle pages).
struct CachedPage {
    k_bytes: Vec<u8>,
    v_bytes: Vec<u8>,
    last_used: u64,
}

/// Per-layer `NVMe` + QSA index for one full-attention layer.
pub struct LayerNvmeState {
    pub centroids: Vec<PageCentroid>,
    pub spilled: Vec<Option<SpilledPage>>,
    lru: HashMap<u32, CachedPage>,
}

impl LayerNvmeState {
    fn new() -> Self {
        Self {
            centroids: Vec::new(),
            spilled: Vec::new(),
            lru: HashMap::new(),
        }
    }

    fn clear(&mut self) {
        self.centroids.clear();
        self.spilled.clear();
        self.lru.clear();
    }
}

/// NVMe-backed QSA KV store with Metal `MTLIOCommandQueue` DMA + `F_NOCACHE` spill file.
///
/// Lazy by design: creates **no file on disk** until the first page spills past `hot_capacity`.
pub struct QsaNvmeKvStore {
    ctx_device: Retained<ProtocolObject<dyn objc2_metal::MTLDevice>>,
    io_queue: Option<Retained<ProtocolObject<dyn MTLIOCommandQueue>>>,
    io_handle: Option<Retained<ProtocolObject<dyn MTLIOFileHandle>>>,
    io_handle_size: u64,
    backing_path: PathBuf,
    file: Option<File>,
    next_file_offset: u64,
    pub kv_format: KvFormat,
    pub hot_capacity: u32,
    pub top_k_pages: usize,
    pub lru_page_budget: usize,
    pub layers: Vec<LayerNvmeState>,
    access_tick: u64,
    pub pages_spilled: u64,
    pub pages_fetched_nvme: u64,
    pub pages_hit_lru: u64,
    /// Reusable staging scratch for `spill_pages_batched` (grown on demand, never shrunk).
    spill_scratch: Vec<u8>,
}

impl QsaNvmeKvStore {
    /// Create a lazy QSA `NVMe` KV store. Does not allocate disk space until `spill_page` is called.
    pub fn new(
        ctx: &MetalContext,
        layer_count: usize,
        kv_format: KvFormat,
        hot_capacity: u32,
        backing_dir: Option<&Path>,
    ) -> crate::Result<Self> {
        let dir = backing_dir.map_or_else(std::env::temp_dir, Path::to_path_buf);
        let pid = std::process::id();
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let backing_path = dir.join(format!("yowie-kv-{pid}-{ts:x}.qsa"));

        // Create Metal 3/4 concurrent high-priority IO command queue for direct NVMe -> Metal DMA.
        let desc = MTLIOCommandQueueDescriptor::new();
        desc.setPriority(MTLIOPriority::High);
        desc.setType(MTLIOCommandQueueType::Concurrent);
        let io_queue = ctx
            .device()
            .newIOCommandQueueWithDescriptor_error(&desc)
            .ok();

        #[cfg(target_os = "ios")]
        let lru_page_budget = 128; // ~4.5 MiB LRU on 4 GB iPhone SE 3
        #[cfg(not(target_os = "ios"))]
        let lru_page_budget = 1024; // ~36 MiB LRU on macOS

        let mut layers = Vec::with_capacity(layer_count);
        for _ in 0..layer_count {
            layers.push(LayerNvmeState::new());
        }

        Ok(Self {
            ctx_device: ctx.device().into(),
            io_queue,
            io_handle: None,
            io_handle_size: 0,
            backing_path,
            file: None,
            next_file_offset: 0,
            kv_format,
            hot_capacity,
            top_k_pages: QSA_DEFAULT_TOP_K_PAGES,
            lru_page_budget,
            layers,
            access_tick: 0,
            pages_spilled: 0,
            pages_fetched_nvme: 0,
            pages_hit_lru: 0,
            spill_scratch: Vec::new(),
        })
    }

    #[must_use]
    pub const fn slot_bytes(&self) -> usize {
        self.kv_format.token_bytes()
    }

    #[must_use]
    pub const fn page_buffer_bytes(&self) -> usize {
        QSA_PAGE_TOKENS as usize * self.kv_format.token_bytes()
    }

    #[must_use]
    pub const fn has_spilled(&self) -> bool {
        self.pages_spilled > 0
    }

    /// Clear all spilled pages and truncate/remove the temporary `NVMe` file.
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.clear();
        }
        self.io_handle = None;
        self.io_handle_size = 0;
        self.file = None;
        self.next_file_offset = 0;
        self.access_tick = 0;
        self.pages_spilled = 0;
        self.pages_fetched_nvme = 0;
        self.pages_hit_lru = 0;
        let _ = std::fs::remove_file(&self.backing_path);
    }

    fn ensure_file(&mut self) -> crate::Result<&File> {
        if self.file.is_none() {
            let f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(&self.backing_path)
                .map_err(|e| Error::InvalidArgument(format!("NVMe KV create failed: {e}")))?;
            // Enable direct disk I/O so 1.7 GiB KV spill never pollutes macOS/iOS unified RAM cache!
            unsafe {
                let _ = fcntl(f.as_raw_fd(), DARWIN_F_NOCACHE, 1_i32);
            }
            self.file = Some(f);
        }
        self.file
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("NVMe KV file not initialized".into()))
    }

    fn refresh_io_handle(&mut self) {
        if self.io_queue.is_none() || self.file.is_none() {
            return;
        }
        if self.io_handle.is_some() && self.io_handle_size >= self.next_file_offset {
            return;
        }
        if let Some(path_str) = self.backing_path.to_str() {
            let ns_path = NSString::from_str(path_str);
            let url = NSURL::fileURLWithPath(&ns_path);
            if let Ok(handle) = self.ctx_device.newIOFileHandleWithURL_error(&url) {
                self.io_handle = Some(handle);
                self.io_handle_size = self.next_file_offset;
            }
        }
    }

    /// Register the INT8 K-centroid for a committed page (even before it spills to `NVMe`).
    pub fn set_page_centroid(
        &mut self,
        full_layer_idx: usize,
        page_id: u32,
        centroid: PageCentroid,
    ) {
        let layer = &mut self.layers[full_layer_idx];
        let idx = page_id as usize;
        if layer.centroids.len() <= idx {
            layer.centroids.resize(idx + 1, PageCentroid::default());
        }
        layer.centroids[idx] = centroid;
    }

    /// Spill one 64-token page (`hot_slot_start..hot_slot_start+valid_tokens`) from Metal `k_cache`
    /// and `v_cache` to `NVMe` (`F_NOCACHE`). Zero-copy read from Apple Silicon shared Metal memory.
    pub fn spill_page(
        &mut self,
        full_layer_idx: usize,
        page_id: u32,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        hot_slot_start: u32,
        valid_tokens: u32,
    ) -> crate::Result<()> {
        let page_bytes = self.page_buffer_bytes();
        let valid_tokens = valid_tokens.min(QSA_PAGE_TOKENS);
        let src_off = hot_slot_start as usize * self.slot_bytes();
        let (k_slice, v_slice) = unsafe {
            (
                &k_cache.as_slice::<u8>()[src_off..src_off + page_bytes],
                &v_cache.as_slice::<u8>()[src_off..src_off + page_bytes],
            )
        };

        // Write the valid slots plus a zeroed tail (a short page must not persist stale
        // hot-buffer bytes), and only advance/record the offset once every write succeeded.
        let file_offset = self.next_file_offset;
        let valid_bytes = (valid_tokens as usize) * self.slot_bytes();
        let tail_bytes = page_bytes - valid_bytes;
        let zeros = vec![0_u8; tail_bytes];

        let file = self.ensure_file()?;
        file.write_all_at(&k_slice[..valid_bytes], file_offset)
            .map_err(|e| Error::InvalidArgument(format!("NVMe KV write K failed: {e}")))?;
        if tail_bytes > 0 {
            file.write_all_at(&zeros, file_offset + valid_bytes as u64)
                .map_err(|e| Error::InvalidArgument(format!("NVMe KV zero K tail failed: {e}")))?;
        }
        file.write_all_at(&v_slice[..valid_bytes], file_offset + page_bytes as u64)
            .map_err(|e| Error::InvalidArgument(format!("NVMe KV write V failed: {e}")))?;
        if tail_bytes > 0 {
            file.write_all_at(&zeros, file_offset + page_bytes as u64 + valid_bytes as u64)
                .map_err(|e| Error::InvalidArgument(format!("NVMe KV zero V tail failed: {e}")))?;
        }
        self.next_file_offset += (2 * page_bytes) as u64;

        let layer = &mut self.layers[full_layer_idx];
        let idx = page_id as usize;
        if layer.spilled.len() <= idx {
            layer.spilled.resize(idx + 1, None);
        }
        layer.spilled[idx] = Some(SpilledPage {
            page_id,
            file_offset,
            valid_tokens,
        });
        self.pages_spilled += 1;
        // Invalidate stale MTLIOFileHandle length if file grew past it.
        if self.next_file_offset > self.io_handle_size {
            self.io_handle = None;
        }
        Ok(())
    }

    /// Spill every page of one layer in a single `write_all_at` burst instead of one syscall per
    /// K/V/tail per page. Pages are assumed contiguous (`page_ids[i] = page_ids[0] + i`) and each
    /// `valid_tokens[i]` slots long, laid out back-to-back at `base_file_offset`. Reuses the
    /// per-page tail-zeroing semantics of `spill_page` (a short page must not persist stale hot
    /// bytes), records a `SpilledPage` per page, advances `next_file_offset`, and invalidates
    /// `io_handle` if the file grew past it. `page_ids` must be non-empty.
    pub fn spill_pages_batched(
        &mut self,
        full_layer_idx: usize,
        page_ids: &[u32],
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        hot_slot_start: u32,
        valid_tokens: u32,
    ) -> crate::Result<()> {
        debug_assert!(!page_ids.is_empty(), "spill_pages_batched requires >= 1 page");
        let page_bytes = self.page_buffer_bytes();
        let slot_bytes = self.slot_bytes();
        let valid_tokens = valid_tokens.min(QSA_PAGE_TOKENS);
        let valid_bytes = (valid_tokens as usize) * slot_bytes;
        let tail_bytes = page_bytes - valid_bytes;
        let n = page_ids.len();

        // Stage every page's K + V (+ zeroed tail) into one reusable scratch buffer, then a
        // single `write_all_at` per layer burst (one syscall instead of 4 per page).
        let page_stride = 2 * page_bytes;
        let total = page_stride * n;
        let file_offset = self.next_file_offset;
        // Clone the `File` handle (a cheap fd dup) so the write below does not hold a borrow on
        // `self` while `spill_scratch` is mutably borrowed for staging.
        let file = self.ensure_file()?.try_clone().map_err(|e| {
            Error::InvalidArgument(format!("NVMe KV clone backing file failed: {e}"))
        })?;
        if self.spill_scratch.len() < total {
            self.spill_scratch.resize(total, 0);
        }
        let staging = &mut self.spill_scratch[..total];
        let src_off = hot_slot_start as usize * slot_bytes;
        let (k_src, v_src) = unsafe {
            (
                &k_cache.as_slice::<u8>()[src_off..src_off + page_bytes * n],
                &v_cache.as_slice::<u8>()[src_off..src_off + page_bytes * n],
            )
        };
        for (i, chunk) in staging
            .chunks_exact_mut(page_stride)
            .enumerate()
            .take(n)
        {
            let (k_dst, v_dst) = chunk.split_at_mut(page_bytes);
            let k_in = &k_src[i * page_bytes..(i + 1) * page_bytes];
            let v_in = &v_src[i * page_bytes..(i + 1) * page_bytes];
            k_dst[..valid_bytes].copy_from_slice(&k_in[..valid_bytes]);
            if tail_bytes > 0 {
                k_dst[valid_bytes..].fill(0);
            }
            v_dst[..valid_bytes].copy_from_slice(&v_in[..valid_bytes]);
            if tail_bytes > 0 {
                v_dst[valid_bytes..].fill(0);
            }
        }

        file.write_all_at(staging, file_offset)
            .map_err(|e| Error::InvalidArgument(format!("NVMe KV batched write failed: {e}")))?;
        self.next_file_offset += total as u64;

        let layer = &mut self.layers[full_layer_idx];
        for (i, &page_id) in page_ids.iter().enumerate() {
            let idx = page_id as usize;
            if layer.spilled.len() <= idx {
                layer.spilled.resize(idx + 1, None);
            }
            layer.spilled[idx] = Some(SpilledPage {
                page_id,
                file_offset: file_offset + (i * page_stride) as u64,
                valid_tokens,
            });
        }
        self.pages_spilled += n as u64;
        // Invalidate stale MTLIOFileHandle length if file grew past it.
        if self.next_file_offset > self.io_handle_size {
            self.io_handle = None;
        }
        Ok(())
    }

    /// Score all spilled pages for `full_layer_idx` against the current rotated query `q_rot`
    /// (`[Q_HEADS=8, 256]`, grouped 4 Q-heads per KV-head) and return up to `top_k` page IDs in
    /// ascending chronological order, always pinning the first `QSA_SINK_PAGES` attention-sink pages.
    #[must_use]
    pub fn select_top_k_pages(
        &self,
        full_layer_idx: usize,
        q_rot: &[f32],
        max_spilled_page_exclusive: u32,
    ) -> Vec<u32> {
        let layer = &self.layers[full_layer_idx];
        let limit = (max_spilled_page_exclusive as usize).min(layer.spilled.len());
        if limit == 0 {
            return Vec::new();
        }
        let budget = self.top_k_pages.max(QSA_SINK_PAGES);
        let mut selected = Vec::with_capacity(budget);

        // Always keep initial attention-sink pages (`0..QSA_SINK_PAGES`) when spilled.
        for p in 0..QSA_SINK_PAGES.min(limit) {
            if layer.spilled[p].is_some() {
                selected.push(p as u32);
            }
        }
        if limit <= budget {
            for p in QSA_SINK_PAGES..limit {
                if layer.spilled[p].is_some() {
                    selected.push(p as u32);
                }
            }
            return selected;
        }

        // Collapse 8 Q-heads into 2 KV-head mean queries (`[2, 256]`) for fast dot scoring.
        let mut q_kv = [[0.0_f32; 256]; KV_HEADS as usize];
        if q_rot.len() >= 8 * 256 {
            for kh in 0..(KV_HEADS as usize) {
                for g in 0..4 {
                    let qh = &q_rot[(kh * 4 + g) * 256..(kh * 4 + g + 1) * 256];
                    for d in 0..256 {
                        q_kv[kh][d] = 0.25_f32.mul_add(qh[d], q_kv[kh][d]);
                    }
                }
            }
        }

        let mut scored: Vec<(f32, u32)> = Vec::with_capacity(limit.saturating_sub(QSA_SINK_PAGES));
        for p in QSA_SINK_PAGES..limit {
            if layer.spilled[p].is_none() {
                continue;
            }
            let score = layer
                .centroids
                .get(p)
                .map_or(0.0, |c| score_centroid(&q_kv, c));
            scored.push((score, p as u32));
        }

        let remain = budget.saturating_sub(selected.len());
        if scored.len() > remain {
            scored.select_nth_unstable_by(remain, |a, b| b.0.total_cmp(&a.0));
            scored.truncate(remain);
        }
        for (_, pid) in scored {
            selected.push(pid);
        }
        selected.sort_unstable();
        selected
    }

    /// Load selected spilled pages for `full_layer_idx` into the prefix of `dst_k` and `dst_v`
    /// Metal buffers (`[page_idx * page_buffer_bytes]`), using LRU cache first and Metal
    /// `MTLIOCommandQueue` DMA (with direct `pread` fallback) for cache misses.
    ///
    /// Returns total valid tokens loaded into `dst_k`/`dst_v`.
    pub fn fetch_pages_into(
        &mut self,
        full_layer_idx: usize,
        page_ids: &[u32],
        dst_k: &mut MetalBuffer,
        dst_v: &mut MetalBuffer,
    ) -> crate::Result<u32> {
        if page_ids.is_empty() {
            return Ok(0);
        }
        let page_bytes = self.page_buffer_bytes();
        let need = page_ids.len().checked_mul(page_bytes).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "fetch_pages_into: {} pages x {page_bytes} bytes overflows usize",
                page_ids.len()
            ))
        })?;
        if dst_k.length() < need || dst_v.length() < need {
            return Err(Error::InvalidArgument(format!(
                "fetch_pages_into destination too small: {} pages need {need} bytes per buffer (dst_k {} bytes, dst_v {} bytes)",
                page_ids.len(),
                dst_k.length(),
                dst_v.length()
            )));
        }
        let mut misses: Vec<(usize, SpilledPage)> = Vec::new();
        let mut loaded_tokens = 0_u32;

        self.access_tick += 1;
        let tick = self.access_tick;

        {
            let (dst_k_bytes, dst_v_bytes) =
                unsafe { (dst_k.as_mut_slice::<u8>(), dst_v.as_mut_slice::<u8>()) };
            let layer = &mut self.layers[full_layer_idx];

            for (slot_idx, &pid) in page_ids.iter().enumerate() {
                let Some(meta) = layer.spilled.get(pid as usize).copied().flatten() else {
                    continue;
                };
                loaded_tokens += meta.valid_tokens;
                let dst_off = slot_idx * page_bytes;
                if let Some(entry) = layer.lru.get_mut(&pid) {
                    entry.last_used = tick;
                    dst_k_bytes[dst_off..dst_off + page_bytes].copy_from_slice(&entry.k_bytes);
                    dst_v_bytes[dst_off..dst_off + page_bytes].copy_from_slice(&entry.v_bytes);
                    self.pages_hit_lru += 1;
                } else {
                    misses.push((slot_idx, meta));
                }
            }
        }

        if misses.is_empty() {
            return Ok(loaded_tokens);
        }

        // Try direct NVMe -> Metal DMA via `MTLIOCommandQueue` for all missed pages in one batch.
        // Commit and register a completion handler; the handler flips an `AtomicBool` and the
        // caller spins briefly on it (the engine async worker tolerates a short spin for the rare
        // spilled page). If it has not fired within ~2 s, fall back to a blocking
        // `waitUntilCompleted()` and mark MTLIO failed so the `pread` path below reloads the pages.
        self.refresh_io_handle();
        let used_mtlio = if let (Some(queue), Some(handle)) = (&self.io_queue, &self.io_handle) {
            let io_cmd = queue.commandBuffer();
            for &(slot_idx, meta) in &misses {
                let dst_off = slot_idx * page_bytes;
                unsafe {
                    io_cmd.loadBuffer_offset_size_sourceHandle_sourceHandleOffset(
                        dst_k.raw(),
                        dst_off,
                        page_bytes,
                        handle,
                        meta.file_offset as usize,
                    );
                    io_cmd.loadBuffer_offset_size_sourceHandle_sourceHandleOffset(
                        dst_v.raw(),
                        dst_off,
                        page_bytes,
                        handle,
                        (meta.file_offset + page_bytes as u64) as usize,
                    );
                }
            }
            let done = std::sync::Arc::new(AtomicBool::new(false));
            let done_cb = std::sync::Arc::clone(&done);
            let handler = RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLIOCommandBuffer>>| {
                done_cb.store(true, Ordering::Release);
            });
            // SAFETY: `handler` is a heap-retained block pointer Metal copies and invokes on
            // completion; the closure only touches the captured `AtomicBool`, which outlives the
            // block because `handler` is kept alive until after the bounded spin below.
            unsafe {
                io_cmd.addCompletedHandler(RcBlock::as_ptr(&handler).cast());
            }
            io_cmd.commit();

            // Bounded spin (~2 s) so we never block the engine worker indefinitely; on timeout,
            // fall back to a blocking wait and treat MTLIO as failed (the `pread` path reloads).
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while !done.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
                std::hint::spin_loop();
            }
            if !done.load(Ordering::Acquire) {
                io_cmd.waitUntilCompleted();
            }
                done.load(Ordering::Acquire) && io_cmd.status() == MTLIOStatus::Complete
        } else {
            false
        };

        // Fallback to direct F_NOCACHE `pread` into shared Metal memory if MTLIO failed.
        if !used_mtlio {
            let file = self
                .file
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("NVMe KV backing file missing".into()))?;
            let (dst_k_bytes, dst_v_bytes) =
                unsafe { (dst_k.as_mut_slice::<u8>(), dst_v.as_mut_slice::<u8>()) };
            for &(slot_idx, meta) in &misses {
                let dst_off = slot_idx * page_bytes;
                file.read_exact_at(
                    &mut dst_k_bytes[dst_off..dst_off + page_bytes],
                    meta.file_offset,
                )
                .map_err(|e| Error::InvalidArgument(format!("NVMe KV read K failed: {e}")))?;
                file.read_exact_at(
                    &mut dst_v_bytes[dst_off..dst_off + page_bytes],
                    meta.file_offset + page_bytes as u64,
                )
                .map_err(|e| Error::InvalidArgument(format!("NVMe KV read V failed: {e}")))?;
            }
        }

        // Populate LRU cache from the freshly loaded Metal buffers so subsequent tokens hit RAM.
        let (dst_k_bytes, dst_v_bytes) =
            unsafe { (dst_k.as_slice::<u8>(), dst_v.as_slice::<u8>()) };
        let per_layer_cap = (self.lru_page_budget / self.layers.len().max(1)).max(8);
        let layer = &mut self.layers[full_layer_idx];
        for &(slot_idx, meta) in &misses {
            self.pages_fetched_nvme += 1;
            if layer.lru.len() >= per_layer_cap
                && let Some((&oldest_pid, _)) = layer.lru.iter().min_by_key(|(_, v)| v.last_used)
            {
                layer.lru.remove(&oldest_pid);
            }
            let dst_off = slot_idx * page_bytes;
            layer.lru.insert(
                meta.page_id,
                CachedPage {
                    k_bytes: dst_k_bytes[dst_off..dst_off + page_bytes].to_vec(),
                    v_bytes: dst_v_bytes[dst_off..dst_off + page_bytes].to_vec(),
                    last_used: tick,
                },
            );
        }

        Ok(loaded_tokens)
    }
}

impl Drop for QsaNvmeKvStore {
    fn drop(&mut self) {
        self.io_handle = None;
        self.file = None;
        let _ = std::fs::remove_file(&self.backing_path);
    }
}

#[inline]
fn score_subblock(q_kv: &[[f32; 256]; KV_HEADS as usize], block: &SubBlockCentroid) -> f32 {
    let mut total = 0.0_f32;
    for kh in 0..(KV_HEADS as usize) {
        let scale = block.scales[kh];
        if scale == 0.0 {
            continue;
        }
        let k_slice = &block.i8_vecs[kh * 256..(kh + 1) * 256];
        let q_slice = &q_kv[kh];
        let mut dot = 0.0_f32;
        for i in 0..256 {
            dot = q_slice[i].mul_add(f32::from(k_slice[i]), dot);
        }
        total = dot.mul_add(scale, total);
    }
    total
}

#[inline]
fn score_centroid(q_kv: &[[f32; 256]; KV_HEADS as usize], centroid: &PageCentroid) -> f32 {
    let mut best = f32::NEG_INFINITY;
    for b in &centroid.blocks {
        best = best.max(score_subblock(q_kv, b));
    }
    if best.is_finite() { best } else { 0.0 }
}
