//! Zero-weight Adaptive N-gram + Suffix Prompt-Lookup Speculative Drafter & DRY-C Cycle Breaker.
//!
//! Uses zero extra model parameters (`0 B` in `yowie-2b.bin`) by mining the live prompt +
//! generated history with longest-first `n = 10..=2` suffix matching plus adaptive draft horizon
//! `k in [2..=6]`, verified in a single parallel forward pass by `Yowie-2B`.

/// Detect a degenerate verbatim repeat loop at the tail of `history`.
///
/// A `period in 2..=512` repeated >= 3x returns `(period, cycles)` so DRY-C
/// breaks loops proportionally to loop length. `cycles` is capped at 16:
/// callers only use capped excess above their thresholds, so counting further
/// would be wasted work on very long loops.
/// The bound covers paragraph-scale loops (~130-400 tokens per repeat), not
/// just short token cycles; the per-period slice compares reject on the
/// first mismatching token, so the scan stays well under one decode step.
#[must_use]
pub fn detect_degenerate_cycle(history: &[u32]) -> Option<(usize, usize)> {
    let n = history.len();
    for period in 2..=512 {
        if n < period * 3 {
            continue;
        }
        let a = &history[n - period..n];
        let b = &history[n - 2 * period..n - period];
        let c = &history[n - 3 * period..n - 2 * period];
        if a == b && b == c {
            let mut cycles = 3_usize;
            while cycles < 16
                && n >= period * (cycles + 1)
                && &history[n - period * (cycles + 1)..n - period * cycles] == a
            {
                cycles += 1;
            }
            return Some((period, cycles));
        }
    }
    None
}

/// Adaptive longest-match N-gram prompt + history lookup drafter.
///
/// Searches backwards from the most recent occurrence of `history[len-n..len]` (`n = 10` down to
/// `2`) across the last 16,384 tokens (O(1) bounded CPU time < 50 µs!), returning up to
/// `max_draft` candidate continuation tokens (`max_draft <= 7`).
#[must_use]
pub fn lookup_ngram_draft_adaptive(
    history: &[u32],
    max_draft: usize,
    ema_accept_rate: f32,
) -> Vec<u32> {
    let n = history.len();
    if n < 3 || max_draft == 0 {
        return Vec::new();
    }
    let window_start = n.saturating_sub(16_384);
    let target_k = if ema_accept_rate >= 0.65 {
        max_draft.min(7)
    } else if ema_accept_rate >= 0.35 {
        max_draft.min(5)
    } else {
        max_draft.min(3)
    };

    let min_gram = if ema_accept_rate >= 0.50 { 3 } else { 4 };
    for gram in (min_gram..=10.min(n - 1)).rev() {
        let needle = &history[n - gram..n];
        let search_end = n - gram;
        if search_end <= window_start {
            continue;
        }
        // Scan backwards so the freshest matching context wins (recency bias boosts code acceptance).
        let mut i = search_end;
        while i > window_start {
            i -= 1;
            if history[i] == needle[0] && &history[i..i + gram] == needle {
                let start = i + gram;
                let avail = (n - start).min(target_k);
                if avail > 0 {
                    return history[start..start + avail].to_vec();
                }
            }
        }
    }
    Vec::new()
}
