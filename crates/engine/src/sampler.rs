//! Sampler and exact distribution-preserving speculative verification for `nano-ai`.

use nano_metal::sampling::TopKCandidate;

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub eos_tokens: Vec<u32>,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.0,
            eos_tokens: vec![248_044, 248_045, 248_046],
            seed: 42,
        }
    }
}

impl SamplingParams {
    /// Deterministic greedy decoding (`temperature = 0`, `top_k = 1`).
    #[must_use]
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SamplingResult {
    pub token_id: u32,
    pub is_eos: bool,
}

pub struct Sampler {
    params: SamplingParams,
    rng_state: u64,
}

impl Sampler {
    #[must_use]
    pub const fn new(params: SamplingParams) -> Self {
        Self {
            rng_state: params.seed ^ 0x9E37_79B9_7F4A_7C15,
            params,
        }
    }

    #[must_use]
    pub const fn is_greedy(&self) -> bool {
        self.params.temperature <= 0.0 || self.params.top_k == 1
    }

    #[must_use]
    pub fn active_top_k(&self) -> usize {
        if self.is_greedy() {
            1
        } else if self.params.top_k == 0 {
            nano_metal::sampling::MAX_TOP_K
        } else {
            self.params.top_k.clamp(1, nano_metal::sampling::MAX_TOP_K)
        }
    }

    #[must_use]
    pub const fn repetition_penalty(&self) -> f32 {
        self.params.repetition_penalty
    }

    /// `(inv_temp, top_p, min_p)` for the GPU `sample_rows` kernel, mirroring `distribution()`.
    #[must_use]
    pub fn gpu_sample_params(&self) -> (f32, f32, f32) {
        (
            1.0 / self.params.temperature.max(1e-5),
            self.params.top_p,
            self.params.min_p,
        )
    }

    #[must_use]
    pub fn is_eos(&self, token_id: u32) -> bool {
        self.params.eos_tokens.contains(&token_id)
    }

    fn next_f32(&mut self) -> f32 {
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as u32 as f32) / ((1_u32 << 24) as f32)
    }

    /// Compute the exact normalized sampling distribution `(token_id, prob)` over `candidates`
    /// after applying `temperature`, `top_k`, `top_p`, and `min_p`.
    #[must_use]
    pub fn distribution(&self, candidates: &[TopKCandidate]) -> Vec<(u32, f32)> {
        if candidates.is_empty() {
            return Vec::new();
        }
        // Non-finite logits (incl. the GPU `u32::MAX`/`-inf` sentinel) never compete:
        // filter them before building probs, since this API is infallible.
        let finite: Vec<TopKCandidate> = candidates
            .iter()
            .filter(|c| c.token_id != u32::MAX && c.logit.is_finite())
            .copied()
            .collect();
        if finite.is_empty() {
            return Vec::new();
        }
        if self.is_greedy() {
            return vec![(finite[0].token_id, 1.0)];
        }
        let k = self.active_top_k().min(finite.len()).max(1);
        let slice = &finite[..k];
        let inv_temp = 1.0 / self.params.temperature.max(1e-5);
        let max_logit = slice[0].logit;
        let mut probs: Vec<(u32, f32)> = slice
            .iter()
            .map(|c| (c.token_id, ((c.logit - max_logit) * inv_temp).exp()))
            .collect();
        let sum: f32 = probs.iter().map(|p| p.1).sum();
        if sum.is_finite() && sum > 0.0 {
            for p in &mut probs {
                p.1 /= sum;
            }
        } else if !sum.is_finite() {
            return Vec::new();
        }
        let min_prob = probs[0].1 * self.params.min_p;
        let mut cum = 0.0_f32;
        let mut kept = 0_usize;
        for &(_, pr) in &probs {
            if kept > 0 && (cum >= self.params.top_p || pr < min_prob) {
                break;
            }
            cum += pr;
            kept += 1;
        }
        probs.truncate(kept.max(1));
        if cum > 0.0 {
            for p in &mut probs {
                p.1 /= cum;
            }
        }
        probs.retain(|&(_, pr)| pr.is_finite());
        probs
    }

    fn sample_from_dist(&mut self, dist: &[(u32, f32)]) -> SamplingResult {
        // Non-finite probs are dropped; never fall through to a non-finite last entry.
        let finite: Vec<(u32, f32)> = dist
            .iter()
            .copied()
            .filter(|&(_, pr)| pr.is_finite())
            .collect();
        if finite.is_empty() {
            return SamplingResult {
                token_id: 0,
                is_eos: true,
            };
        }
        if finite.len() == 1 {
            let id = finite[0].0;
            return SamplingResult {
                token_id: id,
                is_eos: self.is_eos(id),
            };
        }
        let r = self.next_f32();
        let mut acc = 0.0_f32;
        // Fall back to the last finite token: f32 rounding can make the cumulative sum end below 1.
        let mut chosen = finite[finite.len() - 1].0;
        for &(id, pr) in &finite {
            acc += pr;
            if r <= acc {
                chosen = id;
                break;
            }
        }
        SamplingResult {
            token_id: chosen,
            is_eos: self.is_eos(chosen),
        }
    }

    pub fn select_from_candidates(&mut self, candidates: &[TopKCandidate]) -> SamplingResult {
        if candidates.is_empty() {
            return SamplingResult {
                token_id: 0,
                is_eos: true,
            };
        }
        if self.is_greedy() {
            let Some(best) = candidates
                .iter()
                .find(|c| c.token_id != u32::MAX && c.logit.is_finite())
                .map(|c| c.token_id)
            else {
                return SamplingResult {
                    token_id: 0,
                    is_eos: true,
                };
            };
            return SamplingResult {
                token_id: best,
                is_eos: self.is_eos(best),
            };
        }
        let dist = self.distribution(candidates);
        self.sample_from_dist(&dist)
    }

    /// Sample a speculative draft token along with its exact normalized distribution `q`.
    pub fn sample_draft_with_dist(
        &mut self,
        candidates: &[TopKCandidate],
    ) -> (SamplingResult, Vec<(u32, f32)>) {
        let dist = self.distribution(candidates);
        let res = self.sample_from_dist(&dist);
        (res, dist)
    }

    /// Exact Leviathan et al. (2023) rejection sampling verification.
    ///
    /// Preserves the target distribution `p` identically for both greedy and stochastic
    /// (`temperature > 0`, `top_p`, `top_k`) sampling. Passing an empty `draft_dist` treats
    /// `draft_tok` as a deterministic point mass `q(draft_tok) = 1.0` (e.g. N-gram drafts).
    pub fn verify_draft(
        &mut self,
        draft_tok: u32,
        draft_dist: &[(u32, f32)],
        target_candidates: &[TopKCandidate],
    ) -> (bool, SamplingResult) {
        if target_candidates.is_empty() {
            return (
                false,
                SamplingResult {
                    token_id: 0,
                    is_eos: true,
                },
            );
        }
        if self.is_greedy() {
            let Some(best) = target_candidates
                .iter()
                .find(|c| c.token_id != u32::MAX && c.logit.is_finite())
                .map(|c| c.token_id)
            else {
                return (
                    false,
                    SamplingResult {
                        token_id: 0,
                        is_eos: true,
                    },
                );
            };
            return (
                best == draft_tok,
                SamplingResult {
                    token_id: best,
                    is_eos: self.is_eos(best),
                },
            );
        }
        let p = self.distribution(target_candidates);
        let p_d = p
            .iter()
            .find_map(|&(id, pr)| (id == draft_tok).then_some(pr))
            .unwrap_or(0.0);
        let q_d = if draft_dist.is_empty() {
            1.0
        } else {
            draft_dist
                .iter()
                .find_map(|&(id, pr)| (id == draft_tok).then_some(pr))
                .unwrap_or(0.0)
        };
        if p_d > 0.0 && (p_d >= q_d || self.next_f32() * q_d < p_d) {
            return (
                true,
                SamplingResult {
                    token_id: draft_tok,
                    is_eos: self.is_eos(draft_tok),
                },
            );
        }
        // Sample correction token from exact residual `norm(max(0, p(x) - q(x)))`.
        let mut residual: Vec<(u32, f32)> = Vec::with_capacity(p.len());
        let mut res_sum = 0.0_f32;
        for &(id, px) in &p {
            let qx = if draft_dist.is_empty() {
                if id == draft_tok { 1.0 } else { 0.0 }
            } else {
                draft_dist
                    .iter()
                    .find_map(|&(qid, qpr)| (qid == id).then_some(qpr))
                    .unwrap_or(0.0)
            };
            let diff = (px - qx).max(0.0);
            if diff > 0.0 {
                residual.push((id, diff));
                res_sum += diff;
            }
        }
        if res_sum > 1e-12 {
            for entry in &mut residual {
                entry.1 /= res_sum;
            }
            return (false, self.sample_from_dist(&residual));
        }
        (false, self.sample_from_dist(&p))
    }
}
